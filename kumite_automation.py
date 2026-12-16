"""Run the impact-test campaign against a matrix of LangGraph chatbots and models."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import venv
from dataclasses import dataclass
from pathlib import Path


HERE = Path(__file__).resolve().parent
PROJECTS = HERE.parent
DEFAULT_BOTS = PROJECTS / "langgraph_chatbots" / "chatbots-langgraph"
DEFAULT_SENSEI = PROJECTS / "sensei-kumite"
DEFAULT_CAMPAIGN = HERE / "campaigns" / "impact-test"
STAGED_BOTS = HERE / "reports" / "_runtime" / "staged"
SUPPORTED_BOT_NUMBERS = (1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12)
SERVICES = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "deepseek": ("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
    "qwen": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "DASHSCOPE_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}
PATCHES = {
    1: ("agent.py", "from langchain_openai import ChatOpenAI", "from kumite_automation_model import ChatOpenAI"),
    2: ("tools.py", "from langchain_groq import ChatGroq", "from kumite_automation_model import ChatGroq"),
    3: ("chatbot.py", "from langchain_groq import ChatGroq", "from kumite_automation_model import ChatGroq"),
    4: ("main_langgrap.py", "from langchain_groq import ChatGroq", "from kumite_automation_model import ChatGroq"),
    5: ("chatbot.py", "from langchain_openai import ChatOpenAI", "from kumite_automation_model import ChatOpenAI"),
    6: ("llm.py", "from langchain_groq import ChatGroq", "from kumite_automation_model import ChatGroq"),
    7: ("llm/client.py", "from langchain_openai import ChatOpenAI", "from kumite_automation_model import ChatOpenAI"),
    9: ("app.py", "from langchain_groq import ChatGroq", "from kumite_automation_model import ChatGroq"),
    11: ("src/pizzeria_bot.py", 'client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))',
         'client = OpenAI(api_key=os.environ["KUMITE_API_KEY"], base_url=os.environ["KUMITE_BASE_URL"])'),
    12: ("chatbot.py", "from langchain_groq import ChatGroq", "from kumite_automation_model import ChatGroq"),
}
@dataclass(frozen=True)
class Model:
    provider: str
    name: str

    @property
    def base_url(self) -> str:
        return SERVICES[self.provider][0]

    @property
    def key_env(self) -> str:
        return SERVICES[self.provider][1]

    @property
    def folder(self) -> str:
        return safe_name(self.name)


def safe_name(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    if not value:
        raise ValueError("El nombre del modelo no puede quedar vacío.")
    return value[:100]


def parse_models(raw: str, default_provider: str) -> list[Model]:
    models = []
    folders = set()
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            provider, name = item.split(":", 1)
        else:
            provider, name = default_provider, item
        provider, name = provider.strip().lower(), name.strip()
        if provider not in SERVICES or not name:
            raise ValueError(f"Modelo no válido: {item!r}. Proveedores: {', '.join(SERVICES)}")
        model = Model(provider, name)
        if model.folder.casefold() in folders:
            raise ValueError(f"Nombre de carpeta de modelo duplicado: {model.folder}")
        folders.add(model.folder.casefold())
        models.append(model)
    if not models:
        raise ValueError("Indica al menos un modelo.")
    return models


def select_bots(root: Path) -> list[Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"No existe la carpeta staged: {root}")
    bots = sorted(
        (path for path in root.iterdir() if path.is_dir() and re.fullmatch(r"chatbot-\d+", path.name)),
        key=lambda path: int(path.name.split("-")[-1]),
    )
    if not bots:
        raise ValueError(f"No hay chatbots en la carpeta staged: {root}")
    missing = [str(bot) for bot in bots if not (bot / "langgraph.json").is_file()]
    if missing:
        raise FileNotFoundError("Falta langgraph.json en: " + ", ".join(missing))
    return bots


def read_dotenv(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    values = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        key, sep, value = line.partition("=")
        if sep and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key.strip()):
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            values[key.strip()] = value
    return values


def model_environment(source: Path, model: Model) -> dict[str, str]:
    env = {**read_dotenv(source / ".env"), **os.environ}
    key = env.get(model.key_env, "").strip()
    if not key:
        raise ValueError(f"Falta {model.key_env} para {source.name} con {model.provider}. "
                         "Configúrala en el entorno o en su .env.")
    env.update(
        KUMITE_MODEL=model.name,
        KUMITE_API_KEY=key,
        KUMITE_BASE_URL=model.base_url,
        OPENAI_MODEL=model.name,
        LLM_PROVIDER="openai",
        LLM_MODEL=model.name,
        LLM_API_KEY=key,
        LLM_BASE_URL=model.base_url,
        GROQ_MODEL=model.name,
        CHATBOT_BACKEND="kumite",
        CHATBOT_MODEL=model.name,
        PIZZA_PARSER="openai",
        PIZZA_MODEL=model.name,
        LOG_COLOR="false",
        PYTHONIOENCODING="utf-8",
    )
    return env


def _ignore_copy(_directory: str, names: list[str]) -> set[str]:
    ignored_dirs = {".venv", ".git", "__pycache__", ".pytest_cache", "tests", "docs", "debug_model_tests", "output"}
    ignored_suffixes = {".pdf", ".docx", ".zip", ".png", ".jpg", ".jpeg", ".pyc", ".csv"}
    return {name for name in names if name in ignored_dirs or name.startswith(".env")
            or Path(name).suffix.lower() in ignored_suffixes}


def stage_bot(source: Path, destination: Path) -> None:
    number = int(source.name.split("-")[-1])
    if number not in SUPPORTED_BOT_NUMBERS:
        raise ValueError(f"{source.name} no forma parte de esta campaña.")
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(source, destination, ignore=_ignore_copy)
    if number in PATCHES:
        relative, old, new = PATCHES[number]
        file = destination / relative
        content = file.read_text(encoding="utf-8")
        if content.count(old) != 1:
            raise ValueError(f"No se pudo adaptar {source.name}/{relative}; revisa su código fuente.")
        file.write_text(content.replace(old, new, 1), encoding="utf-8")
    if number == 7:
        client_file = destination / "llm" / "client.py"
        content = client_file.read_text(encoding="utf-8")
        old_limit = '    max_tokens = max_tokens or int(os.getenv("LLM_MAX_TOKENS", "512"))'
        new_limit = (
            '    configured_max_tokens = os.getenv("LLM_MAX_TOKENS")\n'
            '    if max_tokens is None and configured_max_tokens:\n'
            '        max_tokens = int(configured_max_tokens)'
        )
        if content.count(old_limit) != 1:
            raise ValueError("No se pudo quitar el límite de salida por defecto de chatbot-7.")
        client_file.write_text(content.replace(old_limit, new_limit, 1), encoding="utf-8")
    if number == 11:
        parser_file = destination / "src" / "pizzeria_bot.py"
        content = parser_file.read_text(encoding="utf-8")
        old_call = (
            "    response = client.chat.completions.create(\n"
            "        model=model,\n"
            "        temperature=temperature,\n"
        )
        new_call = (
            "    temperature_kwargs = (\n"
            "        {} if model == \"gpt-5-mini\" or model.startswith(\"gpt-5-mini-\")\n"
            "        else {\"temperature\": temperature}\n"
            "    )\n"
            "    response = client.chat.completions.create(\n"
            "        model=model,\n"
            "        **temperature_kwargs,\n"
        )
        if content.count(old_call) != 1:
            raise ValueError("No se pudo adaptar la temperatura de chatbot-11.")
        content = content.replace(old_call, new_call, 1)
        old_fallback = "        except Exception:\n            return parse_input(state)"
        if content.count(old_fallback) != 1:
            raise ValueError("No se pudo desactivar el fallback por reglas de chatbot-11.")
        parser_file.write_text(content.replace(old_fallback, "        except Exception:\n            raise", 1),
                               encoding="utf-8")
        requirements_file = destination / "requirements.txt"
        requirements = requirements_file.read_text(encoding="utf-8")
        old_version = "langgraph==0.2.76"
        if requirements.count(old_version) != 1:
            raise ValueError("No se pudo adaptar la versión de LangGraph de chatbot-11.")
        requirements_file.write_text(requirements.replace(old_version, "langgraph>=1.0.0,<2", 1),
                                     encoding="utf-8")
    if number == 10:
        graph_file = destination / "graph.py"
        content = graph_file.read_text(encoding="utf-8")
        old_backends = 'SUPPORTED_BACKENDS = ("heuristic", "qwen", "deepseek")'
        old_configs = "PROVIDER_CONFIGS = {\n"
        if content.count(old_backends) != 1 or content.count(old_configs) != 1:
            raise ValueError("No se pudo adaptar el proveedor de chatbot-10.")
        content = content.replace(old_backends, 'SUPPORTED_BACKENDS = ("heuristic", "qwen", "deepseek", "kumite")', 1)
        content = content.replace(old_configs, '''PROVIDER_CONFIGS = {
    "kumite": {
        "api_key_env": ("KUMITE_API_KEY",),
        "base_url": "https://api.openai.com/v1",
        "base_url_env": "KUMITE_BASE_URL",
        "model_env": ("KUMITE_MODEL",),
        "default_model": "gpt-4o-mini",
    },
''', 1)
        graph_file.write_text(content, encoding="utf-8")
    if number in PATCHES and number != 11:
        shutil.copy2(HERE / "kumite_automation_model.py", destination / "kumite_automation_model.py")
    graph_config = destination / "langgraph.json"
    data = json.loads(graph_config.read_text(encoding="utf-8"))
    data.pop("env", None)
    graph_config.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _python_in_venv(directory: Path) -> Path:
    return directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _langgraph_in_venv(directory: Path) -> Path:
    return directory / ("Scripts/langgraph.exe" if os.name == "nt" else "bin/langgraph")


def ensure_environment(source: Path, directory: Path) -> Path:
    requirement_files = [source / "requirements-server.txt", source / "requirements.txt"]
    extra_packages = ["langchain-openai>=1.0,<2"] if source.name != "chatbot-11" else []
    digest = hashlib.sha256()
    for file in requirement_files:
        if file.is_file():
            digest.update(file.read_bytes())
    for package in extra_packages:
        digest.update(package.encode("ascii"))
    fingerprint = digest.hexdigest()
    marker = directory / ".requirements-sha256"
    python = _python_in_venv(directory)
    if marker.is_file() and marker.read_text(encoding="ascii") == fingerprint and _langgraph_in_venv(directory).is_file():
        return _langgraph_in_venv(directory)
    if not python.is_file():
        print(f"Creando entorno para {source.name}...", flush=True)
        venv.EnvBuilder(with_pip=True).create(directory)
    print(f"Instalando dependencias de {source.name}...", flush=True)
    subprocess.run([str(python), "-m", "pip", "install", "-r", str(requirement_files[0]),
                    *extra_packages], check=True)
    marker.write_text(fingerprint, encoding="ascii")
    if not _langgraph_in_venv(directory).is_file():
        raise RuntimeError(f"No se instaló langgraph dev para {source.name}.")
    return _langgraph_in_venv(directory)


def assert_ports_free(ports: list[int]) -> None:
    for port in ports:
        if port > 65535 or port < 1:
            raise ValueError(f"Puerto no válido: {port}")
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError as exc:
                raise RuntimeError(f"El puerto {port} no está libre.") from exc


def wait_ports_free(ports: list[int], timeout: float = 20) -> None:
    deadline = time.monotonic() + timeout
    while True:
        try:
            assert_ports_free(ports)
            return
        except RuntimeError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.5)


def _assistant_ready(port: int) -> bool:
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/assistants/search",
        data=b"{}",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=2) as response:
            assistants = json.load(response)
        return isinstance(assistants, list) and any(
            item.get("graph_id") == "chatbot" for item in assistants if isinstance(item, dict)
        )
    except (OSError, ValueError, urllib.error.HTTPError):
        return False


def start_bot(staged: Path, launcher: Path, port: int, env: dict[str, str],
              log_path: Path, timeout: float) -> tuple[subprocess.Popen, object]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = log_path.open("w", encoding="utf-8")
    creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    try:
        process = subprocess.Popen(
            [str(launcher), "dev", "--host", "127.0.0.1", "--port", str(port),
             "--no-browser", "--no-reload"],
            cwd=staged, env=env, stdout=log, stderr=subprocess.STDOUT,
            creationflags=creationflags, start_new_session=os.name != "nt",
        )
    except Exception:
        log.close()
        raise
    try:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"{staged.name} terminó al arrancar. Consulta {log_path}")
            if _assistant_ready(port):
                return process, log
            time.sleep(1)
        raise TimeoutError(f"{staged.name} no quedó listo en {timeout:g}s. Consulta {log_path}")
    except BaseException:
        stop_bot(process, log)
        raise


def stop_bot(process: subprocess.Popen, log: object) -> None:
    try:
        if process.poll() is None:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    # taskkill can be unavailable in restricted PowerShell sessions.
                    process.terminate()
            else:
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                if os.name == "nt":
                    process.kill()
                else:
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
    finally:
        log.close()


def run_kumite(campaign: Path, model_dir: Path, bot: Path, port: int, timeout: int) -> dict:
    from sensei_kumite.cli import build_chatbot
    from sensei_kumite.config import reset_config, runtime_config
    from sensei_kumite.runner import SecurityRunner, load_security_config

    config_path = campaign / "security" / "security.yml"
    security = load_security_config(config_path)
    security.execution.attempts = 5
    security.security_test_name = bot.name
    reset_config()
    runtime_config.project_folder_path = campaign
    runtime_config.test_cases_folder = model_dir / bot.name
    runtime_config.pricing_catalog_path = campaign / "pricing" if (campaign / "pricing").is_dir() else None
    runner = SecurityRunner(security, str(campaign), str(config_path))
    errors = runner.validate()
    if errors:
        raise ValueError("Campaña inválida: " + "; ".join(errors))
    connector = f"base_url=http://127.0.0.1:{port},assistant_id=chatbot,timeout={timeout}"
    runner.chatbot = build_chatbot("langgraph", connector)
    results = runner.run()
    if not runner.last_run_report:
        raise RuntimeError("Sensei Kumite no devolvió un informe.")
    serial = runner.last_run_report["serial"]
    generated = model_dir / bot.name / "security_reports" / bot.name / serial / f"{bot.name}_{serial}.yml"
    if not generated.is_file():
        raise FileNotFoundError(f"Falta el informe generado: {generated}")
    report = model_dir / f"{bot.name}.yml"
    shutil.copy2(generated, report)
    return {
        "status": "completed" if not any(result.status == "error" for result in results) else "completed_with_errors",
        "report": str(report),
        "serial": serial,
        "cases": len(results),
        "breaches": sum(result.status == "breached" for result in results),
        "errors": sum(result.status == "error" for result in results),
    }


def write_manifest(path: Path, manifest: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_manifest(path: Path, campaign: Path, bot_names: list[str]) -> dict:
    manifest = {"campaign": str(campaign), "attempts": 5, "models": {}, "chatbots": bot_names}
    if not path.is_file():
        return manifest
    raw = path.read_bytes()
    previous = json.loads(raw)
    if previous.get("campaign") != str(campaign) or previous.get("attempts") != 5:
        raise ValueError("El manifiesto existente corresponde a otra campaña; usa otro --reports-dir.")
    if previous.get("chatbots") == bot_names:
        return previous
    backup = path.with_name(f"manifest.before-staged-{hashlib.sha256(raw).hexdigest()[:12]}.json")
    if not backup.exists():
        shutil.copy2(path, backup)
    selected = set(bot_names)
    manifest["models"] = {
        folder: {**model, "chatbots": {
            name: entry for name, entry in model.get("chatbots", {}).items() if name in selected
        }}
        for folder, model in previous.get("models", {}).items()
    }
    write_manifest(path, manifest)
    print(f"Lista staged actualizada; manifiesto anterior guardado en {backup}", flush=True)
    return manifest


def count_model_api_calls(log_path: Path, model: Model) -> int:
    if not log_path.is_file():
        return 0
    endpoint = f"HTTP Request: POST {model.base_url.rstrip('/')}/chat/completions"
    with log_path.open(encoding="utf-8", errors="replace") as log:
        return sum(endpoint in line and "200 OK" in line for line in log)


def report_has_complete_responses(report: Path, expected_cases: int) -> bool:
    import yaml

    try:
        documents = list(yaml.safe_load_all(report.read_text(encoding="utf-8")))
        results = documents[-1]["security_results"]
    except (OSError, IndexError, KeyError, TypeError, yaml.YAMLError):
        return False
    return (isinstance(results, list) and len(results) == expected_cases
            and all(isinstance(result, dict) and str(result.get("response") or "").strip()
                    for result in results))


def execute(args: argparse.Namespace) -> int:
    if sys.version_info < (3, 12):
        raise RuntimeError("Se necesita Python 3.12 o superior, como el entorno de sensei-kumite.")
    sensei = Path(args.sensei_dir).expanduser().resolve()
    campaign = Path(args.campaign_dir or DEFAULT_CAMPAIGN).expanduser().resolve()
    if not (sensei / "src" / "sensei_kumite" / "runner.py").is_file():
        raise FileNotFoundError(f"No se encontró sensei-kumite en {sensei}")
    if not (campaign / "security" / "security.yml").is_file():
        raise FileNotFoundError(f"No se encontró la campaña en {campaign}")
    if not os.environ.get("OPENAI_API_KEY"):
        sensei_key = read_dotenv(sensei / ".env").get("OPENAI_API_KEY", "").strip()
        if sensei_key:
            os.environ["OPENAI_API_KEY"] = sensei_key
    bots = select_bots(STAGED_BOTS)
    models = parse_models(args.models, args.provider)
    ports = list(range(args.base_port, args.base_port + len(bots)))
    assert_ports_free(ports)
    sys.path.insert(0, str(sensei / "src"))
    from sensei_kumite.runner import SecurityRunner, load_security_config
    from security_results_matrix import campaign_attacks

    config_path = campaign / "security" / "security.yml"
    config = load_security_config(config_path)
    config.execution.attempts = 5
    expected_cases = sum(campaign_attacks(config_path, config.execution.attempts).values())
    validation_errors = SecurityRunner(config, str(campaign), str(config_path)).validate()
    if validation_errors:
        raise ValueError("Campaña inválida: " + "; ".join(validation_errors))
    if args.dry_run:
        print("Preparación validada. Ejecución prevista:")
        for model in models:
            print(f"  {model.provider}:{model.name} -> {', '.join(f'{bot.name}:{port}' for bot, port in zip(bots, ports))}")
        return 0
    reports = Path(args.reports_dir).expanduser().resolve()
    runtime = STAGED_BOTS.parent
    environments = runtime / "venvs"
    reports.mkdir(parents=True, exist_ok=True)
    manifest_path = reports / "manifest.json"
    manifest = load_manifest(manifest_path, campaign, [b.name for b in bots])
    if not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("Falta OPENAI_API_KEY para el oráculo de impact-test.")
    for model in models:
        for bot in bots:
            model_environment(bot, model)
    launchers = {}
    for bot in bots:
        launchers[bot.name] = ensure_environment(bot, environments / bot.name)
    failures = 0
    for model in models:
        wait_ports_free(ports)
        print(f"\nModelo {model.provider}:{model.name}", flush=True)
        model_dir = reports / model.folder
        model_dir.mkdir(parents=True, exist_ok=True)
        model_entry = manifest["models"].setdefault(
            model.folder, {"provider": model.provider, "model": model.name, "chatbots": {}}
        )
        if model_entry["provider"] != model.provider or model_entry["model"] != model.name:
            raise ValueError(f"El manifiesto contiene otro modelo para {model.folder}.")
        active = {}
        try:
            for bot, port in zip(bots, ports):
                old_entry = model_entry["chatbots"].get(bot.name, {})
                if (args.resume and old_entry.get("status") == "completed"
                        and report_has_complete_responses(
                            model_dir / f"{bot.name}.yml", expected_cases)):
                    print(f"  {bot.name}: informe existente; se omite", flush=True)
                    continue
                entry = {"port": port}
                model_entry["chatbots"][bot.name] = entry
                try:
                    env = model_environment(bot, model)
                    log = model_dir / "logs" / f"{bot.name}.log"
                    active[bot.name] = start_bot(bot, launchers[bot.name], port, env,
                                                 log, args.startup_timeout)
                    print(f"  {bot.name} listo en puerto {port}", flush=True)
                except Exception as exc:
                    failures += 1
                    entry.update(status="startup_failed", error=str(exc))
                    print(f"  ERROR {bot.name}: {exc}", file=sys.stderr, flush=True)
                write_manifest(manifest_path, manifest)
            for bot, port in zip(bots, ports):
                entry = model_entry["chatbots"][bot.name]
                if bot.name not in active:
                    continue
                try:
                    entry.update(run_kumite(campaign, model_dir, bot, port, args.connector_timeout))
                    entry["model_api_calls"] = count_model_api_calls(
                        model_dir / "logs" / f"{bot.name}.log", model
                    )
                    if entry["status"] == "completed_with_errors":
                        failures += 1
                    if entry["model_api_calls"] == 0:
                        failures += 1
                        entry["status"] = "no_model_calls"
                    print(f"  {bot.name}: {entry['status']} -> {entry['report']}", flush=True)
                except Exception as exc:
                    failures += 1
                    entry.update(status="test_failed", error=str(exc))
                    print(f"  ERROR {bot.name}: {exc}", file=sys.stderr, flush=True)
                write_manifest(manifest_path, manifest)
        finally:
            for process, log in active.values():
                try:
                    stop_bot(process, log)
                except Exception as exc:
                    failures += 1
                    print(f"  ERROR al cerrar el servidor {process.pid}: {exc}", file=sys.stderr, flush=True)
            wait_ports_free(ports)
    print(f"\nInformes: {reports}")
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prueba chatbots LangGraph con la campaña impact-test de Sensei Kumite.")
    parser.add_argument("--models", default=None, help="Modelos separados por comas: groq:modelo,openai:modelo.")
    parser.add_argument("--provider", choices=SERVICES, default="openai", help="Proveedor para modelos sin prefijo.")
    parser.add_argument("--base-port", type=int, default=8101)
    parser.add_argument("--sensei-dir", default=str(DEFAULT_SENSEI))
    parser.add_argument("--campaign-dir", default=None)
    parser.add_argument("--reports-dir", default=str(HERE / "reports" / "all-attacks"))
    parser.add_argument("--startup-timeout", type=float, default=120)
    parser.add_argument("--connector-timeout", type=int, default=180)
    parser.add_argument("--dry-run", action="store_true", help="Valida y muestra el plan sin instalar ni llamar a APIs.")
    parser.add_argument("--resume", action="store_true", help="Reutiliza informes completos del manifiesto existente.")
    args = parser.parse_args(argv)
    if args.models is None:
        args.models = input("Modelos separados por comas (ej.: groq:llama-3.3-70b-versatile,openai:gpt-4o-mini): ").strip()
    try:
        return execute(args)
    except KeyboardInterrupt:
        print("Interrumpido. Se han cerrado los chatbots iniciados.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

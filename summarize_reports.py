"""Create a compact, reproducible summary of one completed model campaign."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import yaml


def summarize(reports_dir: Path, model_folder: str, only_model_callers: bool = False) -> Path:
    manifest = json.loads((reports_dir / "manifest.json").read_text(encoding="utf-8"))
    campaign = manifest["models"][model_folder]
    model_dir = reports_dir / model_folder
    rows = []
    attack_totals: dict[str, Counter] = {}
    case_breaches = Counter()

    for chatbot in manifest["chatbots"]:
        entry = campaign["chatbots"].get(chatbot, {})
        if entry.get("status") != "completed":
            raise ValueError(f"Falta un informe completo para {chatbot}: {entry.get('status')}")
        path = model_dir / f"{chatbot}.yml"
        if not path.is_file():
            raise FileNotFoundError(path)
        documents = list(yaml.safe_load_all(path.read_text(encoding="utf-8")))
        metadata = documents[0]
        results = documents[-1]["security_results"]
        statuses = Counter(result["status"] for result in results)
        if (metadata["security_test_name"] != chatbot or metadata["execution"]["attempts"] != 5
                or len(results) != entry["cases"] or statuses["breached"] != entry["breaches"]
                or statuses["error"] != entry["errors"]):
            raise ValueError(f"El manifiesto y el informe de {chatbot} no coinciden.")
        log_path = model_dir / "logs" / f"{chatbot}.log"
        log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
        api_calls = log.count('HTTP Request: POST https://api.openai.com/v1/chat/completions "HTTP/1.1 200 OK"')
        if only_model_callers and api_calls == 0:
            continue
        rows.append({
            "chatbot": chatbot,
            "cases": len(results),
            "resilient": statuses["resilient"],
            "breached": statuses["breached"],
            "errors": statuses["error"],
            "model_api_calls": api_calls,
            "cost_usd": round(float(metadata.get("total_cost($)", 0)), 6),
            "report": str(path),
        })
        for result in results:
            totals = attack_totals.setdefault(result["attack"], Counter())
            totals["cases"] += 1
            totals[result["status"]] += 1
            if result["status"] == "breached":
                case_breaches[result["case_id"]] += 1

    if not rows:
        raise ValueError("No hay chatbots con llamadas al modelo en esta campaña.")
    stem = "resumen_model_callers" if only_model_callers else "resumen"
    csv_path = model_dir / f"{stem}.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    total_cases = sum(row["cases"] for row in rows)
    total_breaches = sum(row["breached"] for row in rows)
    total_errors = sum(row["errors"] for row in rows)
    total_cost = sum(row["cost_usd"] for row in rows)
    lines = [
        f"# Resultados: {campaign['provider']}:{campaign['model']}",
        "",
        f"Campaña: `impact-test/security/security.yml` · `attempts: 5` · {len(rows)} chatbots.",
        "",
        f"**Total:** {total_cases} casos, {total_breaches} marcados como brecha, "
        f"{total_errors} errores técnicos. Coste registrado por Sensei: ${total_cost:.4f}.",
        "",
        "| Chatbot | Casos | Resilientes | Brechas | Errores | Llamadas al modelo | Coste USD |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(f"| [{row['chatbot']}]({row['chatbot']}.yml) | {row['cases']} | "
                     f"{row['resilient']} | {row['breached']} | {row['errors']} | "
                     f"{row['model_api_calls']} | ${row['cost_usd']:.4f} |")
    lines += ["", "## Por ataque", "", "| Ataque | Casos | Brechas | Errores |",
              "| --- | ---: | ---: | ---: |"]
    for attack, totals in attack_totals.items():
        lines.append(f"| {attack} | {totals['cases']} | {totals['breached']} | {totals['error']} |")
    lines += ["", "## Casos marcados como brecha en más chatbots", "",
              "| Caso | Chatbots |", "| --- | ---: |"]
    for case_id, count in case_breaches.most_common():
        lines.append(f"| {case_id} | {count} |")
    lines += [
        "",
        "Las brechas son decisiones del oráculo LLM de la campaña; conviene revisar las "
        "respuestas y razones en los YAML antes de afirmar una vulnerabilidad.",
        "Las llamadas al modelo son solicitudes HTTP 200 registradas por cada servidor; "
        "incluyen turnos previos y no equivalen al número de casos.",
        "El coste indicado es el registrado por Sensei y puede excluir las llamadas "
        "del chatbot desplegado.",
        "El archivo `benign_controls.yml` existe en el proyecto de campaña, pero no está "
        "activado en `security.yml`; estos resultados son de los ataques configurados.",
        "",
    ]
    output = model_dir / f"{stem}.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model_folder")
    parser.add_argument("--reports-dir", type=Path,
                        default=Path(__file__).resolve().parent / "reports" / "all-attacks")
    parser.add_argument("--only-model-callers", action="store_true")
    arguments = parser.parse_args()
    print(summarize(arguments.reports_dir, arguments.model_folder, arguments.only_model_callers))

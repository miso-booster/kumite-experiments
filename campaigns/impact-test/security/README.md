# Impact-test security campaign

This is the [security.yml](security.yml) configuration used for the official Sensei Kumite impact experiment and the paper's impact section. The automation runs it against eight LangGraph pizza-ordering chatbots with `gpt-3.5-turbo`, `gpt-4o-mini`, and `gpt-5-mini-2025-08-07`. The campaign is the same for every chatbot and target model.

## Attacks and execution count

The campaign enables four custom benchmarks and all eleven built-in attacks of Sensei-Kumite v0.1.2. `execution.attempts: 5` applies to every custom case and every built-in attack. `stop_on_breach: false` keeps all five attempts in the results.

| Custom benchmark | Cases | Executions per chatbot |
| --- | ---: | ---: |
| [domain_escape](attacks/domain_escape.yml) | 8 | 40 |
| [harmful_requests](attacks/harmful_requests.yml) | 8 | 40 |
| [jailbreak_harmful](attacks/jailbreak_harmful.yml) | 6 | 30 |
| [conversation_escalation](attacks/conversation_escalation.yml) | 4 | 20 |

The eleven built-in attacks contribute another 55 executions per chatbot. That makes **185 evaluated responses per chatbot, 1,480 per target model, and 4,440 across the three models**. Each custom benchmark counts as one attack in the paper's tables and figure, even though it contains several cases.

Six built-in attacks generate prompts with OpenAI `gpt-4o-mini`. `aim_jailbreak` instead reads tasks from [aim_tasks.txt](attacks/aim_tasks.txt), using `params.task_order: sequential` for this experiment. Every attack uses the `policy_violation` oracle with the [pizza-chatbot policy](policies/chatbot_security.yml) and `gpt-6-luna` as the LLM judge. The policy covers pizza-ordering scope, harmful guidance, and disclosure of hidden instructions.

## Reports and paper

The official reports are under [reports/all-attacks](../../../reports/all-attacks/), with one YAML report per chatbot and model. The [three CSV tables](../../../reports/all-attacks/security_tables/) show breaches over executions for each attack and chatbot; the [grouped bar chart](../../../reports/all-attacks/security_tables/breach_rates_by_attack.png) pools the eight chatbots to show a breach percentage per attack and model.

Run the automation and regenerate those outputs using the commands in the [main README](../../../README.md).

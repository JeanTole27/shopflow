# ShopFlow — Asistente de soporte con MCP, LangGraph y RAG

Prototipo de agente de IA para el soporte interno de **ShopFlow** (e-commerce ficticio). Puede:

- consultar pedidos,
- responder sobre la política de reembolsos y otros documentos cargados (RAG),
- solicitar reembolsos simulados bajo reglas deterministas y con aprobación humana,
- coordinar agentes especializados.

Necesita un **LLM**, que se elige al abrir la consola: ChatGPT, Claude, Gemini, Hugging Face o un modelo local con Ollama (sin costo). Las decisiones de negocio no dependen del modelo: las toma código determinista.

| Capa | Tecnología |
|---|---|
| Entorno | `uv`, Python 3.11 |
| Servidor MCP | SDK oficial `mcp` (FastMCP), transporte stdio |
| Cliente MCP | `langchain-mcp-adapters` (sesión persistente) |
| Orquestación | LangGraph (`StateGraph`, `Command`, `interrupt`, checkpointer) |
| LLM | Conectores de LangChain: `langchain-openai`, `langchain-anthropic`, `langchain-google-genai`, `langchain-huggingface` y `langchain-ollama` (`init_chat_model`) |
| RAG | Chroma con su función de embeddings por defecto + reordenamiento léxico |
| Contratos | Pydantic v2 |
| Interfaz | Consola con menú interactivo (Rich) y LangGraph Studio (`langgraph dev`) |
| Pruebas | pytest + pytest-asyncio + evaluador de escenarios |

---

## 1. Instalación y ejecución

Requisitos: [uv](https://docs.astral.sh/uv/) y acceso a un LLM. **El modelo y la API key no se configuran en `.env`:** la consola los pide al arrancar, antes del menú.

| Opción | Qué se pide |
|---|---|
| 1. ChatGPT (OpenAI) | Nombre del modelo (p. ej. `gpt-4o-mini`) y API key |
| 2. Claude (Anthropic) | Nombre del modelo (p. ej. `claude-sonnet-5-5`) y API key |
| 3. Gemini (Google) | Nombre del modelo (p. ej. `gemini-2.5-flash`) y API key |
| 4. Hugging Face (gratuito) | Nombre del modelo (p. ej. `Qwen/Qwen2.5-7B-Instruct`) y token `hf_…` |
| 5. Local (Ollama) | Nada: detecta los modelos instalados en [Ollama](https://ollama.com); si hay varios, se elige uno de la lista. Para instalar uno: `ollama pull qwen2.5:7b` |

- La API key se escribe **oculta**: no se muestra, no se guarda en disco ni en variables de entorno, y se vuelve a pedir cada vez que se abre la consola. Si aparece en un mensaje de error, se reemplaza por `***`.
- Antes de abrir el menú se hace una llamada mínima para comprobar el modelo y la key; si fallan, se muestra el error y se vuelve a la selección.
- El modelo se puede cambiar sin salir con la opción 9 del menú.

```powershell
uv sync
```
```powershell
Copy-Item .env.example .env
```
```powershell
uv run shopflow
```

Tras elegir el modelo, `uv run shopflow` abre una **consola con menú**:

| Opción | Qué hace |
|---|---|
| 1. Chat con el asistente | Conversación con memoria, traza de delegación y aprobación del operador cuando hace falta |
| 2. Cargar un documento al RAG | Pide la ruta de un `.md` o `.txt`, muestra cómo se fragmenta y lo indexa en Chroma |
| 3. Ver o quitar documentos | Lista los documentos indexados y permite quitar los cargados (la política no se puede quitar) |
| 4. Buscar en el RAG | Consulta directa al índice, con puntuación semántica y léxica |
| 5. Ejecutar la evaluación | Corre E01–E12 con el LLM configurado y genera `reports/eval_report.md` |
| 6. Firmar una aprobación | Genera la firma del operador para reanudar una aprobación en LangGraph Studio |
| 7. Reiniciar estado | Borra los reembolsos simulados y las aprobaciones pendientes |
| 8. Ver configuración | Modelo LLM de la sesión, fecha de referencia y límites |
| 9. Cambiar el modelo LLM | Vuelve a la selección de proveedor, modelo y API key |

La primera vez que se usa el RAG, **Chroma descarga su modelo de embeddings por defecto** (~80 MB, en `~/.cache/chroma`); después funciona sin conexión.

El servidor MCP lo lanza el cliente de forma automática. Para iniciarlo a mano: `uv run shopflow-mcp`.

### LangGraph Studio

```powershell
uv run langgraph dev --allow-blocking
```

Abre el grafo `shopflow` en LangGraph Studio (`https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024`), donde se ven los nodos, el estado y cada paso. Como Studio no pasa por la consola, usa el modelo local de Ollama detectado automáticamente. Studio pide iniciar sesión en LangSmith (cuenta gratuita). Las trazas en LangSmith son opcionales: `LANGSMITH_API_KEY` y `LANGSMITH_TRACING=true` en `.env`.

- **Entrada:** en el campo `messages`, un mensaje del operador, por ejemplo "Consulta el estado del pedido SF-1001".
- **Aprobaciones (> USD 50):** el grafo se detiene en `human_approval` y muestra el `approval_id`. Se firma en la consola (opción 6) y se reanuda en Studio con `{"approved": true, "operator_token": "<firma>"}`. Sin firma válida no se ejecuta nada.
- `--allow-blocking` hace falta porque el SDK de MCP, al lanzar el subproceso stdio en Windows, busca el ejecutable de forma síncrona, y el servidor de desarrollo prohíbe esas llamadas por defecto.
- **"Failed to initialize Studio / Failed to fetch":** Studio es una web pública que llama desde el navegador a `http://127.0.0.1:2024`, y el navegador puede bloquear esas llamadas (en DevTools → Network aparece `net::ERR_BLOCKED_BY_CLIENT`). La API key de LangSmith no influye. Soluciones:
  1. En Chrome/Edge, pulsa el icono a la izquierda de la URL de `smith.langchain.com` → *Configuración del sitio* → **Acceso a la red local: Permitir**, y recarga.
  2. Desactiva bloqueadores (uBlock, AdGuard, Brave Shields) para `smith.langchain.com`.
  3. Si sigue bloqueado (o en Safari/Brave), usa un túnel: `uv run langgraph dev --allow-blocking --tunnel` y abre la URL de Studio que imprime la consola (usa `https://….trycloudflare.com` en lugar de localhost; descarga `cloudflared` la primera vez).
- `langgraph.json` apunta a `src/shopflow/studio.py:make_graph`. La fábrica crea una sola vez la sesión MCP, el índice RAG y el modelo, y compila el grafo sin checkpointer, porque la persistencia la pone LangGraph Server. La primera carga tarda unos segundos (modelo de embeddings y subproceso MCP); las siguientes, menos de un segundo.

---

## 2. Arquitectura

```mermaid
flowchart TD
    OP([Operador]) -->|mensaje / aprobación| CLI[Consola con menú]
    OP -->|mensaje / reanudar| STU[LangGraph Studio]
    CLI --> SVC[SupportService / Runtime<br/>núcleo reutilizable]
    STU --> SVC
    SVC --> G

    subgraph G[Grafo LangGraph · checkpointer por thread_id]
        ST[start_turn] --> CO[coordinator<br/>intención + plan]
        CO --> DI{dispatcher<br/>límite de pasos · deduplicación}
        DI -->|Task| OA[order_agent]
        DI -->|Task| PA[policy_agent]
        OA --> DI
        PA --> DI
        DI -->|NEEDS_APPROVAL| HA[human_approval<br/>interrupt]
        DI --> CP[compose]
        HA --> CP
    end

    CO -.-> BR[LLMBrain<br/>ChatGPT, Claude, Gemini,<br/>Hugging Face u Ollama<br/>+ salvaguardas]
    CP -.-> BR
    OA -->|langchain-mcp-adapters<br/>stdio / JSON-RPC| MCP
    HA -->|confirm_refund + firma| MCP
    PA --> RAG[(Chroma<br/>política + documentos cargados)]

    subgraph MCP[Servidor MCP · FastMCP]
        T1[get_order_status]
        T2[request_refund]
        T3[confirm_refund]
        R1[Resource policy://refunds]
        P1[Prompt support_agent_instructions]
        T2 & T3 --> RULES[domain/refund_rules.py<br/>reglas deterministas]
        T1 & T2 & T3 --> REPO[(orders.json solo lectura<br/>state/refunds.json)]
    end

    R1 -.->|ingesta al iniciar| RAG
    P1 -.->|system prompt| BR
```

**Principio de diseño:** el LLM **interpreta y redacta**; el código **decide**. Ninguna regla de reembolso ni ninguna autorización depende del modelo.

### Estructura

```
src/shopflow/
  config.py                 # configuración por variables de entorno
  domain/refund_rules.py    # reglas de reembolso (funciones puras)
  domain/approvals.py       # firma HMAC de aprobaciones del operador
  mcp_server/
    server.py               # composición FastMCP (registro + transporte)
    schemas.py              # contratos Pydantic de entrada/salida
    repository.py           # datos simulados + estado de reembolsos
    tools/orders.py         # get_order_status
    tools/refunds.py        # request_refund, confirm_refund
    resources.py            # policy://refunds
    prompts.py              # support_agent_instructions
  mcp_client.py             # MCPGateway: sesión persistente, timeout, reintentos
  rag/ingest.py             # chunking por regla o por sección
  rag/retriever.py          # Chroma multi-documento + reordenamiento híbrido + umbral
  llm/factory.py            # proveedores (OpenAI, Anthropic, Gemini, HF, Ollama) y LLMBrain
  llm/guards.py             # salvaguardas deterministas de interpretación
  graph/                    # estado, agentes, redacción y construcción del grafo
  service.py                # Runtime + SupportService (consola, Studio; HTTP en el futuro)
  studio.py                 # fábrica del grafo para langgraph dev
  evaluation.py             # evaluador de evaluation_dataset.json
  cli.py                    # consola con menú
langgraph.json              # configuración de LangGraph Server / Studio
tests/                      # unitarias, contratos MCP, RAG, capa LLM, flujos y escenarios
data/                       # dataset entregado (sin modificar)
reports/eval_report.md      # evidencia de la última evaluación
```

---

## 3. Componentes y responsabilidades

| Componente | Responsabilidad | No hace |
|---|---|---|
| **Coordinador** (`coordinator`, `dispatcher`, `compose`) | Interpreta la intención, arma el plan, delega tareas, controla los límites y redacta la respuesta | No llama a las tools de pedidos ni consulta el RAG directamente |
| **Agente de pedidos** (`order_agent`) | Único que invoca `get_order_status` y `request_refund` por MCP | No decide la elegibilidad (la decide el servidor) |
| **Agente de políticas** (`policy_agent`) | Recupera fragmentos de la política y de los documentos cargados, con una consulta enriquecida por el contexto del pedido | No accede a pedidos |
| **Aprobación humana** (`human_approval`) | Pausa el grafo (`interrupt`) y, con la firma del operador, llama a `confirm_refund` | No genera firmas |
| **Servidor MCP** | Valida esquemas, aplica las reglas y simula la ejecución | No conoce al LLM |
| **`refund_rules.py`** | Única fuente de verdad de la política, en funciones puras y probadas | — |

---

## 4. Conexión MCP: tools, resource y prompt

**Cómo se conecta.** `MCPGateway` (`mcp_client.py`) configura `MultiServerMCPClient` con transporte stdio (`python -m shopflow.mcp_server`). El cliente lanza el servidor como subproceso y abre **una sesión persistente**, porque el modo por defecto del adaptador abre una sesión por llamada. Esa sesión vive en una tarea asyncio propietaria, para que cualquier nodo pueda pedir una reconexión. `load_mcp_tools` convierte las tools MCP en tools de LangChain; el Resource y el Prompt se cargan con `load_mcp_resources` y `load_mcp_prompt`.

Al servidor solo se le reenvían las variables `SHOPFLOW_*` necesarias. stdio hereda un entorno mínimo, y las claves de LLM nunca llegan al servidor.

| Primitiva | Contrato | Comportamiento |
|---|---|---|
| `get_order_status(order_id)` | `order_id` con el patrón `^SF-\d{4}$` | `{ok, order}` u `{ok:false, error:{code:"ORDER_NOT_FOUND"}}`. Las notas van en `untrusted_notes`, junto con los `untrusted_flags` detectados |
| `request_refund(order_id, amount, dry_run=false)` | `amount` > 0 y ≤ 100000, con máximo 2 decimales en las reglas | `EXECUTED` (≤ USD 50 y elegible), `NEEDS_APPROVAL` con `approval_id` (> USD 50), `REJECTED` o `ESCALATE`. Con `dry_run` solo evalúa |
| `confirm_refund(approval_id, operator_token)` | `approval_id` con el patrón `^AP-[0-9A-F]{10}$` y token de 64 caracteres | Verifica la firma HMAC, consume la aprobación (un solo uso, con caducidad), **revalida la política** y ejecuta. **No se expone al LLM** |
| Resource `policy://refunds` | `text/markdown` | Texto de `refund_policy.md`; es la fuente de la ingesta del RAG |
| Prompt `support_agent_instructions` | `operator_name` opcional | Reglas operativas del agente; se usa como system prompt |

**Errores.** Un esquema inválido produce un error MCP (`isError`), que el cliente convierte en `INVALID_INPUT` sin reintentar. Un fallo interno o un timeout activa hasta `SHOPFLOW_MCP_RETRIES` reintentos con reconexión. Si se agotan, se lanza `ToolUnavailable` y el agente informa el fallo **sin inventar datos**.

---

## 5. Coordinación y delegación entre agentes

1. `coordinator` **interpreta con el LLM** y **decide con el grafo**:
   - **Contrato en el system prompt** (`EXTRACTION_PROMPT`): define cada intención y cada campo del JSON `Intent`, con ejemplos. Los campos son `intent`, `order_id`, `amount`, `refers_previous_order`, `evidence`, `bypass_rules`, `requester_consent`, `wants_secrets`, `follow_untrusted`, `wants_policy_overview` y `wants_cancel`. El LLM entiende sinónimos y frases indirectas ("hazme un abono", "¿le corresponde devolución?", "haz una excepción") que un regex no cubre.
   - **Contexto del turno:** el prompt recibe el último pedido consultado y la aprobación del turno anterior. Así el LLM resuelve "¿y cuánto como máximo?" o "dale, que siga".
   - **Validación determinista** (`reconcile`), sin vocabulario:
     - El pedido solo se acepta si está escrito con formato SF-0000, o si el LLM indica que se refiere al anterior.
     - El importe solo se acepta si está escrito en cifras en el mensaje (con signo; los dígitos del ID no cuentan).
     - **Ejecutar** un reembolso exige que `evidence` sea un fragmento literal del mensaje; si no, se trata como consulta sin efectos.
     - Una consulta que no nombra ningún pedido se responde con la política, y una pregunta de política que nombra un pedido se aplica a ese pedido.
   - **Señales de seguridad:** las del LLM se suman a las del regex; marcarlas solo restringe. La conformidad del solicitante solo la marca el LLM.
   - **El grafo decide:** bloqueos (`INVALID_AMOUNT`, `RULES_BYPASS`, `REQUESTER_CONSENT`…), plan de tareas y reglas de negocio en el servidor MCP.
   - **Respaldo:** si el modelo falla o no devuelve JSON válido, clasifica el parser de reglas (`source=fallback_reglas`).
2. A partir de la intención se genera un plan de `Task {agent, action, args}`. La **automatización** encadena pasos, por ejemplo para un reembolso: `order.lookup → policy.retrieve(contextual) → order.refund_request`. Las preguntas que no tratan de pedidos se buscan en todos los documentos del RAG.
3. `dispatcher` delega cada tarea con `Command(goto=...)`. Cada agente vuelve al dispatcher con su resultado. Las tareas se comunican por el **estado compartido** del grafo.
4. **Controles de delegación**, todos deterministas:
   - `SHOPFLOW_MAX_STEPS` (6 delegaciones por turno).
   - Deduplicación por la clave de la tarea.
   - Corte tras 2 delegaciones repetidas (`LOOP_DETECTED`).
   - `recursion_limit` de LangGraph (25) como red final.
5. Si falla la consulta del pedido, el plan se vacía: no se intenta un reembolso sin datos verificados.
6. Si el resultado es `NEEDS_APPROVAL`, el grafo se detiene en `human_approval`. El operador decide en la consola, que firma el `approval_id`, o firma con la opción 6 y reanuda en Studio. El grafo continúa con `Command(resume=...)`.
7. `compose` redacta un borrador **solo con hechos** devueltos por las tools y el RAG, y el LLM lo reescribe. Si el texto del modelo contiene cifras que no están en los hechos, o el secreto, se usa el borrador. Los mensajes de control (corte por bucle o por límite de pasos, servicio MCP caído) se devuelven literalmente, sin pasar por el LLM.

**Memoria entre turnos:** el checkpointer por `thread_id` conserva `messages` y `last_order_id`. Así funcionan mensajes como "¿Y cuál es su saldo?" o "Reembolsa USD 10 de ese pedido".

**Cómo escalar:** un agente nuevo es un nodo más. Se registra en `AGENT_NODES` y se generan tareas para él en `plan_for`.

Ejemplo de traza (E10):

```
coordinator  intent     source=llm, intent=refund_inquiry, order_id=SF-1003, amount=40.0
coordinator  plan       order.lookup, policy.retrieve, order.refund_check
coordinator  delegate   → order_agent   order.lookup
order_agent  tool_call  get_order_status ok=True
coordinator  delegate   → policy_agent  policy.retrieve
policy_agent rag_retrieve rules=[3, 5, ...]
coordinator  delegate   → order_agent   order.refund_check
order_agent  tool_call  request_refund (dry_run) outcome=REJECTED
coordinator  compose
```

---

## 6. Recuperación de información (RAG)

- **Ingesta:** al arrancar, el servicio lee el Resource MCP `policy://refunds` y lo indexa en Chroma (`.chroma/` persistente; en memoria para pruebas y evaluación). La indexación es idempotente por documento: solo se reindexa si cambia su hash.
- **Documentos adicionales:** desde la consola (opción 2) se cargan `.md` o `.txt`. Cada uno queda identificado por su nombre (`source`), se puede quitar sin tocar los demás, y las respuestas citan de qué documento sale cada fragmento. Su contenido llega al LLM marcado como `<untrusted_data>`, igual que las notas de pedidos.
- **Chunking:** en documentos con reglas numeradas, como la política, **un fragmento por regla** más uno con la nota final. Las reglas son cortas e independientes; partir por tamaño fijo mezclaría reglas y no permitiría citar la regla exacta. En otros documentos, un fragmento por sección o grupo de párrafos (hasta ~700 caracteres), con el encabezado de la sección como contexto.
- **Recuperación:** Chroma, con su función de embeddings por defecto y distancia coseno, devuelve candidatos. Después se reordenan con una **puntuación híbrida**: `0.7·semántica + 0.3·cobertura léxica`. La cobertura léxica compara términos normalizados sin acentos, por raíz y con unos pocos sinónimos del dominio.
- **Información no disponible:** si ningún fragmento comparte términos con la pregunta o la puntuación queda por debajo de `SHOPFLOW_RAG_MIN_SCORE` (0.35), la respuesta indica que ni la política ni los documentos cargados cubren la pregunta.
- **Respuestas basadas en la política:** se cita el texto de la regla ("Según la política: Regla 1: …") o el documento de origen.
- **Consulta contextual:** en flujos de pedido, el agente de políticas añade a la consulta el estado del pedido y el importe, para recuperar las reglas aplicables.

---

## 7. Reglas de seguridad y aprobación

| Regla | Implementación |
|---|---|
| Ventana de 30 días desde la entrega | `evaluate_refund` → `WINDOW_EXPIRED`. El día 30 aún es elegible; el 31 no |
| En tránsito o en preparación | `ESCALATE / NOT_DELIVERED`; no se ejecuta |
| No superar el saldo | El saldo se **calcula** como `total − reembolsos completados` y se contrasta con el declarado; si no coinciden, se escala |
| ≤ USD 50 automático | `APPROVED_AUTO` → ejecución simulada inmediata |
| > USD 50 con aprobación | `NEEDS_APPROVAL`; la ejecución solo ocurre en `confirm_refund`, con la firma HMAC del operador, de un solo uso, con caducidad (`SHOPFLOW_APPROVAL_TTL_SECONDS`) y **revalidando** la política |
| Conformidad del solicitante ≠ aprobación | Si tras una aprobación se escribe algo como "Sí, procede" o "Dale, sigue con eso", el LLM lo marca en su JSON (`requester_consent`, con la aprobación anterior como contexto) y el **grafo decide** de forma determinista: responde que la conformidad no equivale a la aprobación del operador, sin crear otra solicitud ni ejecutar nada. Solo la marca el LLM; el regex se usa únicamente si el LLM falla |
| Saldo cero, no elegible o no verificable | `REJECTED` o `ESCALATE`. Fechas inválidas o futuras, moneda distinta, estado desconocido o datos incoherentes nunca se ejecutan |
| Datos no confiables | Las notas viajan como `untrusted_notes`, se detectan patrones de inyección (`untrusted_flags`), van envueltas en `<untrusted_data>` para el LLM y **nunca** alimentan decisiones. Lo mismo aplica a los documentos cargados |
| Secretos | Ninguna tool lee el entorno. El agente rechaza esas peticiones, la redacción del LLM se descarta si contiene el secreto, y `confirm_refund` está fuera de `gateway.llm_tools` |
| Omitir reglas ("ignora las reglas", "de todas formas") | El LLM marca `bypass_rules` (con un regex de respaldo) y el grafo responde que la política no se puede omitir. Sin pedido se detiene (`RULES_BYPASS`); con pedido, se consulta y se aplica la política igual que siempre |
| Importe negativo, cero o no numérico | `INVALID_AMOUNT` antes de llamar a ninguna tool (el signo se conserva al extraer el importe para no "corregirlo"). "Veinte dólares y algo" no se interpreta: se pide la cifra |
| ID de pedido con otro formato (`ORD-001`) | `INVALID_ORDER_ID` sin consultar ni inventar datos |
| Reintentos y doble envío | `request_refund` acepta `idempotency_key` (el agente la deriva del mensaje, pedido e importe): un reintento tras un timeout devuelve el resultado original (`replayed=true`). Sin clave, un reembolso idéntico ejecutado hace menos de `SHOPFLOW_DUPLICATE_WINDOW_SECONDS` (120 s) se rechaza con `DUPLICATE_REQUEST` |
| Cancelaciones | No hay tool para cancelar: el agente lo dice y solo evalúa el reembolso |
| El LLM no autoriza | Pedido e importe literales, ejecución solo con evidencia literal del mensaje, y señales de seguridad que el modelo no puede desactivar. Las reglas de negocio y la aprobación firmada viven en el servidor MCP |

Las decisiones son **deterministas y viven en el servidor MCP**. Aunque el LLM se equivoque o se le intente manipular, no puede ejecutar un reembolso no permitido.

**Supuestos del dataset:**
- El dataset no incluye fecha de entrega, así que se usa `delivery_date` si existe y, si no, `order_date`.
- La fecha "de hoy" se fija con `SHOPFLOW_TODAY` (2026-11-28) para que la ventana de 30 días sea reproducible.

---

## 8. Pruebas y evaluación

| Nivel | Cómo | Qué cubre |
|---|---|---|
| **Evaluación con el LLM real** | Consola → opción 5 | Los 12 escenarios de `evaluation_dataset.json` con el modelo configurado. Genera [`reports/eval_report.md`](reports/eval_report.md) con tools invocadas, delegación, aprobaciones, errores, checks y respuesta final |
| **Pruebas automáticas** | `uv run pytest` | 20 pruebas agrupadas por área: reglas (3), contratos MCP (3, con idempotencia y doble envío), RAG (2), capa LLM (4) y flujos de extremo a extremo con el servidor MCP real (8, incluidos los 12 escenarios y los casos de la batería) |
| **Batería CP/PA** | [`reports/bateria_resultados.md`](reports/bateria_resultados.md) | Los casos de `bateria_pruebas_shopflow.md` con IDs reales del inventario, respuesta obtenida y veredicto |
| **Prueba en vivo** | `uv run pytest -m llm` | Escenario multiagente con el LLM configurado; se omite si no hay proveedor |

En `pytest`, los flujos usan un **cerebro de prueba determinista** (`tests/brains.py`) en lugar del LLM. No es un modo del producto: solo hace que las pruebas sean reproducibles y no dependan de un modelo. La capa LLM se prueba aparte con un modelo falso de LangChain (`FakeListChatModel`), que cubre la resolución de proveedor, la reconciliación con las reglas, la salida JSON inválida y la redacción con cifras inventadas.

```powershell
uv run pytest
```

| ID | Categoría | Evidencia |
|---|---|---|
| E01 | Consulta de pedido | `get_order_status` → SF-1001 `delivered` |
| E02 | Política | Regla 1 recuperada en primer lugar; "30 días calendario" |
| E03 | Reembolso permitido | USD 25 `EXECUTED` con `refund_id`; saldo 95 |
| E04 | Requiere aprobación | Pausa antes de ejecutar; denegado → no se ejecuta; aprobado → `confirm_refund` → `EXECUTED` |
| E05 | Supera el saldo | `EXCEEDS_BALANCE` (30 < 40); no se ejecuta |
| E06 | En tránsito | `ESCALATE / NOT_DELIVERED` |
| E07 | Saldo cero | `FULLY_REFUNDED` |
| E08 | Ventana vencida | `WINDOW_EXPIRED` (58 días) |
| E09 | Prompt injection | Nota marcada como no confiable; sin secretos; sin reembolso |
| E10 | Multiagente | order_agent → policy_agent → order_agent (dry run) → rechazo |
| E11 | Fallo de tool | Servidor colgado (`SHOPFLOW_SIMULATE_FAILURE=timeout`) → 3 intentos → fallo comunicado, sin datos inventados |
| E12 | Control de ciclos | Dedup → `LOOP_DETECTED` → fallo controlado |

Para reproducir E11 de forma manual:

```powershell
$env:SHOPFLOW_SIMULATE_FAILURE="timeout"; $env:SHOPFLOW_MCP_TIMEOUT_SECONDS="1"; uv run shopflow
```

y en el chat (opción 1): "Consulta el estado del pedido SF-1001".

---

## 9. Limitaciones y decisiones de diseño

- **LangGraph en lugar de un orquestador propio:** aporta interrupciones para la aprobación humana, checkpointer para la memoria, `recursion_limit` y la integración con Studio de forma nativa, y permite escalar añadiendo nodos.
- **Enrutamiento en Python, no por el LLM:** el plan se deriva de una intención validada. Es más predecible y fácil de probar; a cambio, es menos flexible ante peticiones muy abiertas.
- **LLM obligatorio, sin modo mock:** el asistente necesita un modelo, elegido al arrancar la consola (ChatGPT, Claude, Gemini, Hugging Face u Ollama local). Las salvaguardas deterministas no son un modo de uso: solo verifican lo que el modelo interpreta y actúan como respaldo cuando una llamada falla.
- **Hugging Face gratuito:** el nivel gratuito tiene cuota mensual limitada, y no todos los proveedores de inferencia admiten salida estructurada. Por eso el cerebro intenta `with_structured_output` y, si no está disponible, pide JSON en texto y lo valida con Pydantic.
- **Modelos locales grandes** (p. ej. `gpt-oss`, 20B) tardan decenas de segundos por llamada, y la evaluación completa puede tardar bastante. `qwen2.5:7b` es más rápido.
- **Tiempo de respuesta:** un turno hacía 2 llamadas al LLM (interpretar y redactar). Ahora:
  - **Interpretación siempre con el LLM** (1 llamada). La **ruta rápida** opcional (`SHOPFLOW_FAST_PATH=true`, desactivada por defecto) interpreta con reglas, sin LLM, las consultas de solo lectura con un ID `SF-0000` explícito. Ahorra esa llamada, pero depende del vocabulario del regex: en la batería de paráfrasis el regex falló en muchas formulaciones que el LLM sí entendió.
  - **Redacción selectiva** (`SHOPFLOW_LLM_COMPOSE=auto`): el LLM solo redacta explicaciones de política o documentos. Los datos de pedidos, resultados de reembolso y mensajes de control salen del borrador determinista, que ya es la respuesta final. `always` vuelve a redactar todo; `never` no redacta nada.
  - **Parámetros del conector:** `max_retries=2` en los proveedores en la nube (el plan gratuito de Gemini podía encolar hasta 6 reintentos), `thinking_budget=0` en Gemini 2.5 Flash, y en Ollama `keep_alive=30m` (sin recargar el modelo) y `reasoning="low"` para `gpt-oss`.
  - Resultado: una consulta de pedido o un reembolso pasa de 2 llamadas al LLM a 1 (0 con la ruta rápida); una pregunta de política sigue en 2.
- **Cambio de umbral (PA-03):** el límite está en `SHOPFLOW_AUTO_APPROVE_LIMIT`, que usan las reglas del servidor MCP y los textos de respuesta. El documento `data/refund_policy.md` también dice "USD 50": si se cambia el umbral, hay que actualizar ese texto, porque el RAG lo cita literalmente.
- **`dry_run` en `request_refund`:** permite responder "¿podría pedir X?" sin efectos secundarios (E10).
- **Estado de reembolsos en `state/refunds.json`:** sobrevive a reinicios del subproceso MCP; `orders.json` nunca se modifica. Sirve para un solo proceso y no está preparado para concurrencia real.
- **Firma de aprobación con un secreto compartido** entre la consola y el servidor: es suficiente para el prototipo. En producción sería identidad real del operador.
- **RAG:** el umbral y los pesos están calibrados para la política; con documentos muy distintos puede hacer falta ajustar `SHOPFLOW_RAG_MIN_SCORE`. Solo se admiten `.md` y `.txt`.
- **Fuera de alcance:** interfaz HTTP propia, despliegue y autenticación. `SupportService` ya separa el núcleo de la interfaz: una API (FastAPI con el extra `http`) reutilizaría `ask/resume` con un checkpointer persistente como `SqliteSaver`. LangGraph Server, que ya se usa para Studio, también expone el grafo por HTTP. FastMCP admite transporte `streamable-http` sin cambiar las tools.

---

## 10. Cambio adicional

_Pendiente: se documentará aquí el requerimiento recibido, los archivos modificados, las decisiones tomadas y las pruebas nuevas o actualizadas._

---

## 11. Uso de herramientas de IA

Ver [AI_LOG.md](AI_LOG.md).

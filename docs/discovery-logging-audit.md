# Discovery-Logging: Bestandsaufnahme und umgesetzte Spezifikation

Stand: 2026-12-02. Die Bestandsaufnahme beschreibt den Code vor der Umsetzung, insbesondere den
standardmäßig konfigurierte `iterative_embedding_filter`, sowie der Quellcode
der in `uv.lock` festgelegten OpenInference-Instrumentierung (Version 2.5.3).
Für die Bestandsaufnahme lagen keine Laufzeit-Logs vor. Die abgestimmten
JSON-Logs und die verbindliche Boundary-Prüfung sind inzwischen implementiert
und mit simulierten SDK-Antworten sowie einem echten Disk-Cache verifiziert.
Es wurden keine echten LLM-Aufrufe ausgeführt.

## Ergebnis der Bestandsaufnahme

Das ursprüngliche Logging reichte teilweise für eine Analyse, aber nicht für eine
lückenlose Rekonstruktion jeder Discovery-Entscheidung pro Agent, Query und Runde.
Die wesentlichen Lücken sind die Zuordnung von Boundary-Rang zu Agentenname,
der verlässliche Export des ausgegebenen Reasonings und durchgehend eindeutige
Aufrufkennungen.

| Gesuchte Information | Vorhanden | Einschränkung |
| --- | --- | --- |
| Alle verfügbaren Agenten, z. B. `A1` | Stage-1-Input | `DataAgent.name` ist die eindeutige Kennung; ein separates ID-Feld gibt es nicht. Custom-Span-I/O wird im Datei-Tracing nicht exportiert. |
| Agenten im Boundary-Fenster | Rang, Tabellen-/Spaltenbeschreibung und L2 im INFO-Log | Die Rangzeilen enthalten keinen Agentennamen. |
| Vom Boundary-LLM ausgewählte Kandidaten | Kumulierte Entscheidungen `rank → is_relevant` | Keine explizite Kandidatenliste mit Namen pro Query; Ränge sind Query-spezifisch. |
| Einzelentscheidung pro Kandidat | Name, `is_relevant`, matched queries, covered/missing aspects | Die INFO-Zeile hat keine Runde; Ablehnungen haben keine verpflichtende Begründung. |
| Bestätigte Agenten pro Runde | `confirmed=[...]` mit Rundennummer | Boundary-Auswahl und Bestätigung sind unterschiedliche Entscheidungen. |
| Weitere Discovery-Runden | Rundennummer, Queries, Completeness-Flags, neue Queries und mehrere Stop-Meldungen | Keine einheitliche Abschlussmeldung für alle Abbruchpfade, insbesondere das Rundenlimit. |
| Sonderaufrufe | Rollen für Boundary Finder, Relevance, Completeness, Decomposer und Schema Description | Boundary Finder und Decomposer erhalten keine Runde-/Query-/Expansion-Kennung. |
| Modellseitig ausgegebenes Reasoning | Raw conversation im Runner, SDK-Tracing bei echten Modellaufrufen | Kein allgemeiner Discovery-Transkript-Writer; tatsächliche Reasoning-Inhalte hängen vom Provider und SDK ab. |
| Cache-Wiederverwendung | Ergebnisse fließen weiterhin in Filter-Logs und interne Custom-Spans | Kein Cache-Hit-Flag; kein neuer SDK-Modellaufruf bei einem Treffer; Custom-Span-I/O fehlt im Datei-Export. |

## Welche Dateien entstehen

`register_default_hooks()` in `src/scripts/utils/setup.py` schreibt Stage-I/O
sowie `usage.csv` und `usage.json`. Der normale Script-Lauf aktiviert Datei-Tracing
und schreibt über `logging.conf` INFO-Meldungen nach `stderr.log`; `stdout.log`
erfasst die Standardausgabe.

- `stage_1_input.json`: Query und alle Data Agents mit Name und Datenquelle.
- `stage_1_output_filtered_relevant_agents.json`: alle und endgültig relevanten
  Data Agents; keine vollständige Historie der Auswahlentscheidungen.
- `stderr.log`: Discovery-Runden, Boundary-Ränge und -Entscheidungen,
  Einzelentscheidungen, bestätigte Agenten und mehrere Abbruchgründe.
- `traces.jsonl`: exportierte SDK-/Custom-Spans. Die festgelegte OpenInference-
  Version exportiert Custom-Spans als CHAIN mit Namen, übernimmt aber deren
  `data` einschließlich Ein-/Ausgaben nicht als Attribute. Echte Modellaufrufe
  erzeugen zusätzlich instrumentierte SDK-Spans mit Modell-Ein-/Ausgaben.
- `usage.csv` / `usage.json`: Rollen, Anzeigenamen, Modell und Tokenverbrauch.
  Die dort erzeugte `call_id` wird nicht als gemeinsame Kennung in die
  Entscheidungslogs oder Transkripte durchgereicht. Reasoning-Tokenzahlen sind
  keine Entscheidungsbegründung.

Der Markdown-/JSON-Transkript-Writer ist nur im Completeness-Evaluationsworker
registriert (`src/scripts/completeness_evaluation/worker.py`,
`on_llm_completed`). Dort werden alle empfangenen Rollen außer
`EXECUTION_DATA_AGENT_QUERY` geschrieben; der Evaluationsablauf startet mit einem
vorbereiteten Plan in der Execution. Dieser Writer ist daher kein allgemeiner
Transkript-Export für normale Discovery-Läufe.

## Konkrete Lücken und ihre Ursachen

### Boundary-Rang ist keine Agentenkennung

`_build_ranked_lines()` in `stages/discovery/_llm_steps.py` kennt den Agentennamen,
schreibt aber nur `[rank] description ... (L2=...)`. `BoundaryResult` enthält
lediglich Rang, Relevanz und eine gewünschte Fenstererweiterung.

Ein Rang kann bei unterschiedlichen Queries zu unterschiedlichen Agenten gehören.
Zwei Agenten mit identischer Tabellenbeschreibung sind anhand dieser Logzeile
nicht zuverlässig unterscheidbar. Neue Zeilen einer Fenstererweiterung werden
nicht einzeln im INFO-Log ausgegeben; dort stehen nur alte/neue Fenstergröße und
die Anzahl neuer Agenten. Die zurückgegebenen Kandidaten schließen bereits
bestätigte Agenten aus, ohne diese Unterscheidung separat zu protokollieren.

### Custom-Span-Inhalte fehlen im Datei-Export und werden intern überschrieben

OpenInference 2.5.3 verarbeitet in `OpenInferenceTracingProcessor.on_span_end()`
Response-, Generation-, Function-, MCP-, Handoff- und Agent-Span-Daten. Die
Ein-/Ausgaben von `CustomSpanData.data` werden nicht übernommen.
`FileSpanExporter` exportiert nur die resultierenden OpenTelemetry-Attribute.
Damit fehlen die zusammengeführten Custom-Span-Inhalte im standardmäßigen
`traces.jsonl`, einschließlich der finalen Filterzusammenfassung dort.

`tracing.own_span()` reicht die Inhalte explizit an Langfuse weiter, wenn dieses
aktiviert ist. Für einen solchen Export ist zusätzlich folgende Kollision relevant:

`llm/runner.py` verwendet den Anzeigenamen als Schlüssel für Ein-/Ausgaben im
aktuellen Custom-Span. `observability/tracing.py` führt diese Dictionaries mit
Ersetzen gleichnamiger Schlüssel zusammen.

Boundary Finder und Decomposer werden ohne `agent_name` aufgerufen. Deshalb
verwenden mehrere Queries, Fenstererweiterungen und Runden jeweils denselben
Schlüssel für diese Rolle. Frühere Werte werden im internen gemeinsamen
Custom-Span überschrieben. Das bedeutet nicht, dass auch jeder einzelne
instrumentierte SDK-Span verloren geht; diese zusätzliche Spur muss separat
ausgewertet werden und entsteht bei Cache-Treffern nicht neu.

Relevance-Aufrufe haben dagegen `round N - agent_name` als Anzeigenamen;
Completeness-Aufrufe haben `round N`. Im INFO-Log der Einzelentscheidung fehlt die
Rundennummer dennoch. Das lokale Span-Exportformat schreibt `parent_id`, aber
keine eigene top-level `span_id` oder `trace_id`; eine vollständig verkettbare
Hierarchie ist damit über diese Felder allein nicht verfügbar.

### Entscheidungsbegründung aus dem ausgegebenen Reasoning

`AgentRelevanceResult` enthält `is_relevant`, `covered_aspects` und
`missing_aspects`. Der Prompt verlangt leere covered/missing strings für
irrelevante Agenten. Ein `false` erklärt daher nicht zwingend, weshalb ein Agent
abgelehnt wurde. Boundary-, Completeness- und Decomposer-Ausgaben haben kein
explizites Begründungsfeld.

Der Runner hält `continuation_input` einschließlich vom SDK bereitgestellter
Reasoning-Items vor und übergibt sie an `AGENT_COMPLETED`. Die Standard-Hooks
speichern diese Rohdaten nicht als eigenes Transkript. Für das gewünschte Logging
genügen laut Nutzerentscheidung das ausgegebene Reasoning und die tatsächliche
Entscheidung; ein zusätzliches Begründungsfeld wird nicht verlangt. Das Fehlen
solcher Output-Felder ist damit allein keine Anforderungslücke.

### Fehlende Aufrufe sind nicht eindeutig erklärbar

Die Schema-Beschreibung wird nur bei fehlenden Kommentaren aufgerufen; die
entsprechenden Call-/Skip-Meldungen in `agent_registry/utils.py` sind DEBUG und
erscheinen bei der aktuellen INFO-Konfiguration nicht. Registry-Daten können
zusätzlich aus dem In-Memory-Cache stammen.

Bei einem LLM-Cache-Treffer feuert der Runner `AGENT_COMPLETED` mit der
gespeicherten Usage erneut, ohne den SDK-Runner neu auszuführen. Die
Usage-Erfassung unterscheidet diesen Fall nicht von einem echten Aufruf.
Damit belegt ein Usage-Eintrag keinen neuen Netzaufruf.

Der LLM-Cache-Schlüssel enthält außerdem weder das Modell noch die
Reasoning-Konfiguration. Nach einem Modellwechsel kann deshalb ein früheres
Ergebnis wiederverwendet werden, während die Usage-Erfassung den aktuell
konfigurierten Modellnamen aufzeichnet. Die CSV allein belegt dann nicht,
welches Modell das gespeicherte Ergebnis tatsächlich erzeugt hat.

`AGENT_COMPLETED` wird erst nach erfolgreicher Rückgabe ausgelöst. Fehlerhafte
Aufrufe fehlen daher in dieser Hook-Historie und den daraus abgeleiteten
Usage-Einträgen. HTTP-Wiederholungsversuche des Providers werden nicht als
eigene fachliche Ereignisse erfasst.

## Festgelegte Anforderungen

Die Antworten auf die erste Entscheidungsrunde legen fest:

1. **Scope:** Die gesamte Discovery, einschließlich Schema-Beschreibung,
   Boundary-Erweiterungen, Einzelprüfung, Completeness und Decomposer.
2. **Begründung:** Das vom Modell ausgegebene Reasoning plus die tatsächliche
   Entscheidung reichen aus. Kein zusätzliches Begründungsfeld und keine
   zusätzlich erzeugte Erklärung. Entscheidungen sind häufig true/false,
   können bei Sonderaufrufen aber auch neue Queries oder Beschreibungen sein.
3. **Identität:** Eindeutige Zuordnung zu Run, Discovery-Runde, Query, Phase und
   gegebenenfalls Boundary-Erweiterung sowie zum bestehenden Agentennamen.
   Boundary-Kandidaten und bestätigte Agenten bleiben unterscheidbar.
4. **Minimaler Inhalt:** Jede einzelne Log-Datei enthält nur die für ihre
   Entscheidung benötigten Informationen. Der Inhalt wird pro Log-Typ abgestimmt.
5. **Cache:** Cache-Treffer werden sichtbar. Zusätzliche Protokollierung von
   Retries, Fehlern und sonstiger Aufrufhistorie gehört nicht zum gewünschten Ausbau.
6. **Dateiformat:** Alle hier abgestimmten Discovery-Entscheidungslogs werden
   als JSON geschrieben.
7. **Boundary-Datei:** Eine Datei pro Boundary-Aufruf, mit Runde, Query und
   Window-Index im Dateinamen, beispielsweise `boundary_r0_q0_w0.json`. Inhalt:
   Cache hit/miss, der tatsächlich übergebene Prompt einschließlich Suchquery
   und Rangliste, Agentennamen mit Rängen und true/false, ausgegebenes Reasoning
   und `expand_to_rank`. Die Query braucht neben dem Prompt keine zweite Kopie.
8. **Promptumfang:** Wenn ein Log einen Prompt enthält, wird der vollständig
   gerenderte User-Prompt mit den übergebenen Daten gespeichert. Die je Rolle
   gleichbleibenden System-Instructions werden nicht pro Datei dupliziert.
9. **Individuelle Relevanzentscheidungen:** Alle geprüften Agenten werden in
   einer gemeinsamen JSON-Datei pro Discovery-Runde zusammengefasst, etwa
   `relevance_r0.json`. Pro Agent werden Agentenname, kurze Verweise auf die
   zugeordneten Query-IDs, Cache hit/miss, ausgegebenes Reasoning und das tatsächliche Ergebnis mit
   `is_relevant`, `covered_aspects`, `missing_aspects` gespeichert. Die Agenten
   stehen unter `agents`; ihre User-Prompts stehen separat im `prompts`-Objekt.
10. **Completeness-Datei:** Eine JSON-Datei pro Prüfung, etwa
    `completeness_r0.json`, mit Cache hit/miss, User-Prompt (Originalquery,
    Coverage der bisher bestätigten Agenten und fehlgeschlagene Suchqueries),
    ausgegebenem Reasoning und dem Ergebnis mit `is_complete`,
    `data_not_available`, `queries`.
11. **Decomposer-Datei:** Eine JSON-Datei pro Aufruf, etwa
    `decomposer_r0.json`, mit Cache hit/miss, User-Prompt (Originalquery und
    fehlgeschlagene Suchqueries), ausgegebenem Reasoning und erzeugten `queries`.
12. **Schema-Beschreibung:** Alle entsprechenden LLM-Aufrufe werden gemeinsam
    in `schema_descriptions.json` gespeichert. Pro Agent: Agentenname, Cache
    hit/miss, ausgegebenes Reasoning und erzeugte Tabellen-/Spalten-/
    Datenbankbeschreibungen. Die User-Prompts mit den Schemas stehen separat
    im `prompts`-Objekt, nach Agentenname getrennt. Die Aufrufe liegen vor den Filterrunden.
13. **Rundenübersicht:** Eine kleine `discovery.json` enthält Queries und IDs
    pro Runde, tatsächlich zur Einzelprüfung weitergereichte Kandidaten pro
    Query, die am Ende bestätigten Agenten und den Endegrund. Prompts und
    Reasoning bleiben in den Detaildateien.
14. **Verbindliche Boundary-Validierung:** Vor der Übernahme einer Antwort wird
    geprüft, dass für jeden tatsächlich im aktuellen Prompt gezeigten Rang
    genau eine Entscheidung vorliegt. Doppelte oder nicht gezeigte Ränge sind
    ebenfalls ungültig. Die Prüfung gilt für neue und gecachte Antworten.
    Bei Erweiterungen wird gegen die tatsächlich gezeigte Teilmenge geprüft,
    nicht gegen alle Ränge bis zur Fenstergröße. Eine unvollständige Antwort
    darf nicht in die Kandidatenauswahl eingehen.
15. **Ungültige Boundary-Antwort:** Die Discovery bricht mit einer klaren
    Fehlermeldung zu fehlenden/doppelten/unbekannten Rängen ab. Ein zusätzlicher
    LLM-Aufruf zur Korrektur wird nicht automatisch gestartet.

Die Boundary-Rangliste enthält aktuell natürlichsprachliche Tabellen- und
Spaltenbeschreibungen mit L2-Werten. Sie enthält nicht durchgehend technische
Tabellen-/Spaltennamen und keine Agentennamen. Das Logging speichert die
tatsächliche Eingabe und ergänzt das Rang-zu-Agentenmapping aus dem Filter.

## Vereinbarte Logdateien

Die fünf LLM-Log-Typen, die Rundenübersicht, die verbindliche Boundary-Prüfung
und der Abbruch bei ungültigen Antworten sind bestätigt und implementiert.
Die Dateien liegen im konfigurierten Ausgabeordner. Detaildateien entstehen
für die tatsächlich ausgeführten beziehungsweise aus dem LLM-Cache bedienten
Prüfungen; die gruppierten Dateien werden am Ende der Discovery geschrieben.

| Datei | Gruppierung | Inhalt |
| --- | --- | --- |
| `boundary_rN_qM_wK.json` | Je Boundary-Aufruf | User-Prompt, Ränge/Agentennamen/Entscheidungen, Reasoning, Cache-Treffer, `expand_to_rank`; bei Abweichungen die tatsächliche Übernahme durch den Filter |
| `relevance_rN.json` | Alle individuellen Prüfungen einer Runde | Je Agent: Name, Query-IDs, Cache-Treffer, Reasoning, `is_relevant`, `covered_aspects`, `missing_aspects` |
| `completeness_rN.json` | Je Completeness-Prüfung | User-Prompt, Cache-Treffer, Reasoning, `is_complete`, `data_not_available`, `queries` |
| `decomposer_rN.json` | Je Decomposer-Aufruf | User-Prompt, Cache-Treffer, Reasoning, `queries` |
| `schema_descriptions.json` | Alle Schema-Beschreibungsaufrufe | Je Agent: Name, Cache-Treffer, Reasoning, erzeugte Beschreibungen |
| `discovery.json` | Gesamter Discovery-Lauf | Queries/IDs pro Runde, tatsächliche Kandidaten pro Query, finale Agenten, Endegrund |

Alle fünf LLM-Logtypen enthalten ein eigenes `prompts`-Objekt. Bei einzelnen
Aufrufen enthält es `user`; in Relevance- und Schema-Beschreibungslogs enthält
es je Agent ein Objekt mit `user`. Die Agenteneinträge liegen dort separat
unter `agents`. Gespeichert wird der gerenderte User-Prompt. Das Reasoning stammt unverändert aus der tatsächlich
gelieferten SDK-Konversation, auch bei Cache-Treffern. Fehlt lesbares Reasoning,
bleibt dieser Wert leer (`null`); es wird keine Erklärung erzeugt.

Jede Boundary-Entscheidung enthält außerdem `relevance_ground_truth`. Die
Referenz stammt aus `extra.relevant_data_agents` der ursprünglichen Input-Query:
`true` für dort aufgeführte Agenten, `false` für andere Agenten. Fehlt die
Referenzliste, ist der Wert `null`; eine ausdrücklich leere Liste ergibt
`false`. Diese Annotation gilt auch für Subquery-Fenster und Cache-Treffer,
beschreibt aber die Relevanz zur ursprünglichen Query. Sie wird ausschließlich
für das Logging verwendet und fließt nicht in LLM-Prompts oder Cache-Keys ein.

Runde, Query und Erweiterung werden über die Dateinamen und Query-IDs verbunden.
`wK` bezeichnet den Window-Index: `w0` ist das anfängliche Fenster, `w1` das
erste erweiterte Fenster und so weiter.
Der vorhandene Ausgabeordner ordnet die Dateien dem Run zu. Logging-Metadaten
werden außerhalb der gehashten LLM-Argumente ergänzt, um bestehende Cache-Einträge
weiterverwenden zu können.

**Boundary-Sonderfälle.** Die erste Entscheidung für einen Rang bleibt
wirksam, auch wenn das LLM bei einer Erweiterung eine andere Entscheidung
liefert. Bereits bestätigte Agenten können erneut im Fenster erscheinen, werden
aber nicht erneut an die Einzelprüfung weitergereicht. Für einen Rang, für den
in keiner bisherigen Boundary-Antwort eine Entscheidung vorliegt, konnte der
ursprüngliche Filter den Default false verwenden. Jetzt wird jede Antwort vor
der Übernahme gegen alle tatsächlich gezeigten Ränge geprüft. Fehlt eine
Entscheidung, ist ein Rang doppelt oder wurde ein nicht gezeigter Rang
beantwortet, wird die ungültige Antwort samt Validierungsfehler geloggt und
die Discovery bricht ab. Parallel laufende Boundary-Prüfungen werden beendet.
Lücken in der Rangfolge eines erweiterten Fensters sind erlaubt; geprüft
wird die gezeigte Teilmenge, nicht der gesamte Zahlenbereich.
Für die vollständige Nachvollziehbarkeit werden die tatsächliche LLM-Ausgabe
und ihre Übernahme durch den Filter unterschieden. Zusatzangaben bleiben auf
abweichende Entscheidungen beziehungsweise bereits bestätigte Agenten begrenzt.
Der ursprüngliche Vorschlag, fehlende Entscheidungen nur als null zu loggen
und mit Default false weiterzulaufen, ist durch die verbindliche
Vollständigkeitsprüfung ersetzt.

**Ungültige Boundary-Antwort.** Die Discovery bricht mit einer
klaren Fehlermeldung ab.

## Verifikation

Alle 18 Tests der Testsuite bestehen. Die Testsuite prüft
Mehrfachrunden, Fenstererweiterungen, Gruppierung, Query-Zuordnung, Decomposer,
Schema-Beschreibungen, alte Cache-Payloads ohne Cache-Hit-Feld sowie den Abbruch
bei fehlenden/doppelten/unbekannten Rängen und die Beendigung paralleler Calls.
Lint- und Typprüfung für die geänderten Module bestehen ebenfalls.
Zusätzliche Tests prüfen die Ground-Truth-Zuordnung aus dem normalen Inputpfad,
fehlende gegenüber leeren Referenzlisten und geänderte Labels bei vollständig
gecachten LLM-Ergebnissen. Außerdem werden die Prompt-Zuordnung je Agent, die
vollständige Unterdrückung zusätzlicher Logs und Collector-Aktivität bei
deaktiviertem Toggle sowie die weiterhin aktive Boundary-Validierung geprüft.

- Ein mehrteiliger Discovery-Lauf lässt sich anhand der JSON-Dateien über
  Runden, Queries, Fenstererweiterungen, Kandidaten und finale Agenten verfolgen.
- Derselbe Lauf mit vollständigem Cache erhält dieselben Entscheidungen und
  Reasoning-Inhalte, markiert die Treffer und benötigt keine neuen Modellaufrufe.
- Fehlende, doppelte oder nicht gezeigte Boundary-Ränge führen vor der
  Kandidatenauswahl zum Abbruch, auch bei gecachten Antworten.
- Bei Erweiterungen mit zuvor verworfenen Rängen wird nur die tatsächlich
  gezeigte Teilmenge verlangt; die Lücken in der Rangfolge sind zulässig.
- Relevanzentscheidungen einer Runde liegen gemeinsam unter `agents`; die
  vollständigen User-Prompts sind separat unter `prompts` einklappbar.

Ein ADR ist derzeit nicht erforderlich: Es wurde noch keine schwer umkehrbare
Architekturentscheidung zwischen tatsächlichen Alternativen getroffen.

## Erweiterung: Prompt-Objekte und Logging-Toggle

Die neue Anforderung hebt die bisherigen Prompt-Ausnahmen für individuelle
Relevanzprüfungen und Schema-Beschreibungen auf. Prompts sollen überall, wo ein
LLM-Aufruf protokolliert wird, enthalten sein und in einem eigenen JSON-Objekt
stehen, damit ein Viewer sie einklappen kann. Alle sechs zusätzlichen
Discovery-Logtypen sind gemeinsam über einen Toggle steuerbar.
Diese Erweiterung ist bestätigt und implementiert:

1. **Promptstruktur:** Ein eigenes `prompts`-Objekt pro Datei.
   Bei einzelnen Calls enthält es `user`; bei gemeinsamen Agentendateien
   enthält es je Agent ein Objekt mit `user`. Die bisherigen Agentenarrays
   werden unter `agents` geführt, neben `prompts`.
2. **Toggle:** `discovery.decision_logging`, standardmäßig `true`,
   damit das derzeitige Verhalten erhalten bleibt. `false` unterdrückt alle
   sechs neuen Dateien und die Sammlung ihrer Prompt-/Reasoning-Inhalte. Die
   verbindliche Boundary-Validierung bleibt immer aktiv.
3. **Ablaufübersicht:** `discovery.json` bleibt die Ablaufübersicht;
   die tatsächlichen Prompts stehen in den fünf LLM-Logtypen. Die Übersicht
   hat keinen eigenen LLM-Aufruf und somit keinen eigenen LLM-Prompt.

Der bisher vereinbarte Promptumfang (gerenderter User-Prompt) bleibt bestehen.
Die User-Prompts sind aus der SDK-Konversation auch bei alten Cache-Treffern
verfügbar. Zusätzlich liegen die gerenderten Instructions und User-Messages
im Runner vor dem Cache-Lookup vor; beide sind Teil des bestehenden Cache-Keys.
Logging-Metadaten und der Toggle dürfen diesen Key nicht verändern.

## Cache: gespeicherte Inhalte und Zuordnung

Der aktuelle LLM-Runner speichert ein `AgentRunResult` als Pickle-Wert. Dieses
enthält die strukturierte Entscheidung (`output`), die vom SDK zurückgegebene
Konversation (`continuation_input`) und die Usage. Die Konversation kann
Reasoning-Items enthalten. Der Runner übergibt Entscheidung und Konversation
auch bei Cache-Treffern an `AGENT_COMPLETED`. Ein schlanker Log-Export kann
deshalb denselben Exportpfad für neue und wiederverwendete Ergebnisse verwenden.

Die festgelegte Agents-SDK-Version 0.20.0 kopiert bei Chat Completions
`reasoning_content` unverändert nach `reasoning.summary[].text`. Der Feldname
`summary` bedeutet hier nicht, dass der SDK den Text gekürzt hat. Lesbare
Thinking-Blöcke können zusätzlich in `reasoning.content` liegen; der bisherige
Markdown-Renderer liest nur `summary`. Ein neuer Export muss die tatsächlich
vorhandenen lesbaren Reasoning-Felder berücksichtigen.

| Benötigte Information | Aus dem gespeicherten Ergebnis | Bei erneutem Discovery-Lauf verfügbar |
| --- | --- | --- |
| Entscheidung, Coverage oder neue Queries | Ja, in `output` | Ja |
| Vom SDK ausgegebenes Reasoning | Wenn ursprünglich in `continuation_input` vorhanden | Ja, aus dem gespeicherten Ergebnis |
| Suchquery und ausgegebene Nachrichten | In der gespeicherten Konversation | Ja |
| Agentennamen hinter Boundary-Rängen | Kein eigenes gespeichertes Mapping | Ja, aus der aktuellen Rangliste |
| Discovery-Runde und Fenstererweiterung | Keine eigenen Metadaten | Ja, aus dem aktuellen Filterablauf |
| Cache-Treffer | Der Trefferstatus wird je Aufruf ermittelt | `Cache.get()` liefert `found`; der Runner meldet den Treffer über den Observer und `cache_hit` |

Eine alte Cache-Datei allein ist kein vollständiges historisches Laufprotokoll:
Der Dateiname ist ein Hash; die zur Hash-Bildung verwendeten Argumente und
Aufruf-Metadaten werden nicht separat gespeichert. Historische Rundenzuordnung
und Boundary-Agentenmapping lassen sich deshalb daraus allein nicht verlässlich
rekonstruieren. Bei einem erneuten Lauf müssen diese Zuordnungen aus dem
aktuellen Discovery-Kontext kommen. Nicht ursprünglich gespeichertes Reasoning
kann der Cache nicht nachliefern.

Für einen reinen Cache-Replay müssen alle benötigten Einträge existieren. Ein
Throw-on-miss-Modus kann neue Modellaufrufe bei fehlenden Einträgen verhindern.
Logging-Kennungen sollten außerhalb der gehashten Aufrufargumente ergänzt werden,
damit die bestehende Cache-Zuordnung erhalten bleibt. Der vorhandene Helper
`load_cache_file()` erwartet eine ältere Wrapper-Struktur und ist kein geeigneter
Reader für die vom aktuellen Runner direkt gespeicherten Ergebnisse.

Für die Bestandsaufnahme wurden keine realen Anwendungs-Cache-Dateien gefunden; der konfigurierte
Cluster-Cache unter `/mnt/labstore/.../.cache` ist lokal nicht verfügbar. Die
Speicherstruktur und SDK-Konvertierung wurden geprüft, aber weder reale
Reasoning-Inhalte aus einem vorhandenen Cache noch dessen Vollständigkeit.

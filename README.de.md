# Gemeinsamer Arbeitsspeicher für mehrere vLLM-Instanzen

*[English version](README.md)*

Mehrere vLLM-Instanzen auf einem Server können sich teilen, was sie schon gelesen haben. Hat eine Instanz einen langen Text verarbeitet, kommt er danach aus dem Arbeitsspeicher, bei jeder Instanz und auch nach einem Neustart. Er muss nicht neu berechnet werden.

Das Ablegen und Laden kann vLLM schon selbst, eine Änderung an vLLM ist nicht nötig. Zwei Dinge fehlten: etwas, das den Speicher nicht volllaufen lässt, und ein Weg, die Größen richtig zu wählen. Beides liefert dieses Rezept.

Alles hier haben wir auf einem Server mit einem Modell und einer vLLM-Fassung gemessen ([Stand 22b4575](https://github.com/vllm-project/vllm/commit/22b45754ab824e0c46dd482731087a3fb8adef4f), 25. Dezember 2026). Wer eine andere Fassung nutzt, sollte es erst selbst prüfen.

## Was es bringt

| Text | Geprüfte Texte | Neu gelesen | Aus dem Arbeitsspeicher |
|---|---|---|---|
| 32.000 Token | 13 | 4.280 Token/s | 56.400 Token/s |
| 128.000 Token | 6 | 3.140 Token/s | 93.500 Token/s |
| 249.000 Token | 1 | 2.410 Token/s | 125.300 Token/s |
| 430.000 Token | 1 | 1.780 Token/s | 76.800 Token/s |

Das Tempo ist die Textlänge geteilt durch die Zeit bis zum ersten Token. Eine Instanz hat die Texte gelesen, eine zweite, frisch gestartete hat sie aus dem Arbeitsspeicher geholt. Beim längsten Text hat sie nebenher noch andere Anfragen beantwortet.

- **Die Antworten sind genauso gut.** Nach dem Laden waren 226 von 226 Suchfragen zu den Texten und 20 von 20 Fragen zu Bildern richtig.
- **Nichts wurde spürbar langsamer.** Neue Texte wurden mit 99 bis 100 % des üblichen Tempos gelesen, ein Schreibschritt dauerte nicht länger, und nach einer kurzen Folgefrage kam das erste Token 4 ms später.
- **Im Alltag ist der Gewinn klein.** Die meisten Gespräche liegen bei der nächsten Frage noch im Speicher der Grafikkarte. Nachgespielt an unserem eigenen Alltag sparte der Speicher rund 1,4 % des gesamten Einlesens, rund um Neustarts etwa 6 %. Er hilft vor allem nach einem Neustart, wenn ein Gespräch die Instanz wechselt und wenn ein langer Text wiederkommt, den die Karte schon verdrängt hat.

## Wie es arbeitet

```text
Karte 1 ──► Zwischenstufe, 16 GB ──┐
Karte 2 ──► Zwischenstufe, 16 GB ──┼──► gemeinsames RAM-Laufwerk, 52 GB ◄── Putzer
Karte 3 ──► Zwischenstufe, 16 GB ──┘
```

Während eine Instanz liest, kopiert vLLM jedes fertige Stück in eine *Zwischenstufe* im Arbeitsspeicher und von dort als Datei auf ein gemeinsames RAM-Laufwerk (`tmpfs`). Der Dateiname ist eine Prüfsumme über den Text bis zu dieser Stelle. Deshalb findet jede Instanz dasselbe Stück unter demselben Namen. Beginnt ein Text mit etwas, das die Karte nicht mehr hat, lädt vLLM diese Dateien, statt neu zu rechnen.

Alte Dateien löscht vLLM hier nie, und eine Obergrenze gibt es nicht. Darum kümmert sich `kv_store_cleaner.py`: Das Programm löscht zuerst, was am längsten nicht gebraucht wurde, und gibt Speicher zurück, wenn er auf dem Server knapp wird.

Die Anleitung von vLLM selbst: [KV offloading guide](https://docs.vllm.ai/en/latest/features/kv_offloading_usage.html).

## Einrichten

Nötig sind Linux 6.4 oder neuer, systemd, Docker, Python 3 und eine vLLM-Fassung mit `OffloadingConnector` und dessen Stufe `fs`. Alle Instanzen an einem gemeinsamen Speicher müssen dieselbe vLLM-Fassung, dieselben Gewichte und dieselben Einstellungen haben.

Es sind die Befehle, die wir selbst benutzen, nur mit neutralen Namen und Pfaden. Bei uns ist der Putzer außerdem an bestimmte Rechenkerne gebunden und schreibt sein Protokoll in eine Datei.

### 1. Größen wählen

Zusammen braucht es: Zahl der Instanzen mal Zwischenstufe, plus der gemeinsame Teil. Bei uns 3 × 16 GB + 52 GB = 100 GB.

- **Zwischenstufe:** Sie muss alle Gespräche fassen, die eine Instanz abwechselnd beantwortet. Ist sie zu klein, werden Folgefragen langsamer (siehe unten).
- **Gemeinsamer Teil:** Je größer, desto weiter reicht er zurück. Unsere 52 GB reichen rund eine Stunde zurück, in vollen Zeiten rund 20 Minuten.
- **Platz für alles andere:** Wir legen das Laufwerk nur an, wenn außer seiner Größe noch mindestens 40 GB Arbeitsspeicher frei sind.

Wie viel Platz ein Gespräch braucht, hängt vom Modell ab. Am besten mit den Größen von oben anfangen, einen langen Text schicken und nachsehen, wie stark der Speicher wächst: `sudo du -sh /run/vllm-kv-store`. Bei unserem Modell brauchen 128.000 Token 1,9 GB, in eine Zwischenstufe von 16 GB passen also etwa acht solche Gespräche.

### 2. RAM-Laufwerk anlegen

```bash
sudo mkdir -p /run/vllm-kv-store
sudo mount -t tmpfs -o size=52g,mode=0700,noexec,nosuid,nodev,noswap,strictatime,mpol=interleave vllm-kv-store /run/vllm-kv-store
```

- `strictatime` hält jeden Lesezugriff fest. Nur so weiß der Putzer, was noch gebraucht wird.
- `noswap` verhindert, dass der Speicher auf die Platte ausgelagert wird. Dafür braucht es Linux 6.4.
- `mode=0700` lässt nur root hineinsehen, denn in den Dateien steckt der Stand von Gesprächen. Der Container mit vLLM muss deshalb als root laufen, das ist beim offiziellen Abbild die Vorgabe.
- `mpol=interleave` verteilt den Speicher auf beide Prozessoren. Bei nur einem Prozessor weglassen.

Mit `findmnt /run/vllm-kv-store` prüfen, ob das Laufwerk wirklich da ist. Ohne es würde vLLM `/run` füllen, und in einem gewöhnlichen Ordner löscht der Putzer nichts.

### 3. Putzer starten

```bash
sudo install -D -m 644 kv_store_cleaner.py /opt/vllm-kv-store/kv_store_cleaner.py
sudo systemd-run --unit=vllm-kv-store-cleaner \
  -p Restart=always -p RestartSec=2 -p StartLimitIntervalSec=0 -p Nice=5 \
  -p PrivateNetwork=yes -p NoNewPrivileges=yes -p MemoryMax=1G \
  /usr/bin/python3 -I /opt/vllm-kv-store/kv_store_cleaner.py --dir /run/vllm-kv-store
```

Ist der Speicher zu mehr als 93 % voll, schafft der Putzer Platz bis 88 %. Hat der Server weniger als 16 GB Arbeitsspeicher übrig, gibt er so viel her, dass es wieder 20 GB sind. Was er getan hat, zeigt `journalctl -u vllm-kv-store-cleaner`.

Er sieht alle 2 Sekunden nach. Die freien 7 % (3,6 GB von 52 GB) müssen alles fassen, was die Instanzen in dieser Zeit schreiben. Bei einem kleineren Speicher oder viel schnelleren Karten `--high` niedriger oder `--interval` kürzer wählen.

Der Putzer braucht ein eigenes Laufwerk, nie `/dev/shm` oder `/run`. Schafft er Platz, löscht er dort Dateien mit den Endungen `.bin` und `.tmp`, egal wem sie gehören.

Nach einem Neustart des Servers sind Laufwerk und Putzer weg. Dann Schritt 2 und 3 wiederholen, bevor vLLM startet.

### 4. Jede Instanz mit dem Speicher starten

Bei `docker run` ergänzen:

```bash
  --shm-size 32g \
  --mount type=bind,source=/run/vllm-kv-store,target=/kv-store \
  -e VLLM_KV_CACHE_LAYOUT=LBNHC \
```

Und bei den Schaltern von vLLM:

```bash
  --enable-prefix-caching \
  --enable-prompt-tokens-details \
  --kv-transfer-config '{
    "kv_connector": "OffloadingConnector",
    "kv_role": "kv_both",
    "kv_load_failure_policy": "recompute",
    "kv_connector_extra_config": {
      "spec_name": "TieringOffloadingSpec",
      "cpu_bytes_to_use": 17179869184,
      "secondary_tiers": [{"type": "fs", "root_dir": "/kv-store/my-model-8bit-v1"}]
    }
  }'
```

- `cpu_bytes_to_use` ist die Größe der Zwischenstufe in Bytes, hier 16 GiB.
- `--shm-size` muss größer sein als die Zwischenstufe. vLLM legt sie in `/dev/shm` an, und Docker erlaubt dort ohne diese Angabe nur 64 MB. Bricht vLLM mit einem Fehler zu `/dev/shm` ab, liegt es daran.
- `kv_load_failure_policy` muss auf `recompute` stehen. Fehlt eine Datei, liest vLLM diesen Teil dann neu. Mit der Vorgabe `fail` scheitert die ganze Anfrage.
- `root_dir` braucht für jede Fassung der Gewichte einen eigenen Ordner. Die Gewichte selbst sieht sich vLLM nicht an. Liegen sie immer unter `/model`, kann es zwei Fassungen eines Modells nicht unterscheiden.
- `VLLM_KV_CACHE_LAYOUT` ist freiwillig. Sonst ordnet vLLM den Speicher der Karte mit diesem Schalter anders an (`LBHNC`). Wir sind bei der Anordnung geblieben, die wir vorher gemessen hatten, und haben beide nicht verglichen.
- `--mount` benutzen, nicht `-v`. Fehlt der Ordner, bricht `--mount` mit einem Fehler ab. `-v` legt dagegen einen gewöhnlichen Ordner an, der dann `/run` füllt.

### 5. Prüfen, ob es klappt

Einen langen Text an eine Instanz schicken, dann denselben Text an eine andere. In der zweiten Antwort sollte `usage.prompt_tokens_details.cached_tokens` fast so hoch sein wie die Textlänge. Der Zähler `vllm:external_prefix_cache_hits_total` unter `/metrics` zeigt, wie viele Token aus dem Speicher kamen.

## Worauf man achten muss

- **Eine zu kleine Zwischenstufe macht Folgefragen langsamer.** Bei jeder Frage bietet vLLM das ganze Gespräch noch einmal zum Ablegen an. Was nicht mehr in der Zwischenstufe steht, kopiert es erneut von der Karte, auch wenn es die Datei längst gibt, und das erste Token wartet darauf. Bei sechs Gesprächen mit je 128.000 Token im Wechsel kam das erste Token mit 8 GB Zwischenstufe 321 ms später, mit 16 GB nur 33 ms.
- **Die Zwischenstufe ist fest belegt,** solange die Instanz läuft. Der Putzer kann nur den gemeinsamen Teil zurückgeben.
- **Fassungen nicht mischen.** Bei einer anderen vLLM-Fassung oder anderen Speichereinstellungen den Speicher leeren oder ein neues `root_dir` nehmen. Im Ordnernamen steckt nicht alles: Bei der Ausgabe v0.36.0 fehlt zum Beispiel die Anordnung im Kartenspeicher.
- **Ältere vLLM-Fassungen** teilen Dateien nur, wenn `PYTHONHASHSEED` bei allen Instanzen denselben Wert hat. Die Anleitung zu v0.28 verlangt das noch.
- **Nur unter Leuten teilen, die einander vertrauen.** An der Antwortzeit lässt sich erkennen, ob jemand denselben Text schon geschickt hat. Wer in den Speicher schreiben darf, kann außerdem Antworten verändern, denn vLLM prüft nur die Länge einer Datei, nicht ihren Inhalt.
- **Modelle mit Bildeingabe** nehmen mit diesem Schalter auch vorberechnete Bildwerte von außen an (`enable_mm_embeds`). Die Anleitung von vLLM empfiehlt das nur für vertrauenswürdige Nutzer, weil eine falsche Form den Dienst abstürzen lassen kann.
- **„block I/O failed“ im Protokoll von vLLM** ist meist harmlos. Eine Datei war schon weg, oder das Laufwerk war kurz voll. vLLM liest den Text dann neu.

## Wie wir geprüft haben

Regeln und Grenzen standen fest, bevor wir gemessen haben.

- **Wiedergefunden:** Alle 21 langen Texte kamen zu mindestens 99,4 % aus dem Speicher, ein Gespräch über fünf Runden bis ans Ende der letzten Frage.
- **Keine falschen Treffer:** Bei Texten mit einer geänderten Nummer in der Mitte nannte das Modell nie die alte Nummer.
- **Schäden:** Wir haben Dateien gekürzt, Dateien gelöscht, das Laufwerk ganz gefüllt und den Putzer Dateien löschen lassen, während sie geladen wurden. Jede Antwort war trotzdem richtig.
- **Endloses Nachdenken:** Bei Temperatur 0 kam das Modell manchmal zu keinem Ende, mit dem Speicher bei 4 von 20 Texten und ohne ihn bei 3 von 20. Keine dieser 40 Antworten nutzte Daten aus dem Speicher.
- **Der erste Versuch ist durchgefallen:** Mit 8 GB Zwischenstufe überschritt die Probe mit sechs Gesprächen unsere Grenze. Alle Ergebnisse mit dem Speicher stammen hier aus dem zweiten Durchgang mit 16 GB, außer wo 8 GB dabeisteht.

Das Modell war Muse Glimmer 1.5 30B mit eigenen 8-Bit-Gewichten, einem kleinen Vorschlagsmodell und FlashInfer in 13 der 52 Schichten, eine Karte mit 64 GB je Instanz, auf einem Server mit zwei Prozessoren und 256 GB Arbeitsspeicher. Das Abbild war `vllm/vllm-openai:nightly-22b45754ab824e0c46dd482731087a3fb8adef4f`. Anderswo werden die Zahlen anders aussehen.

**In genau dieser Form noch nicht gelaufen:** Auf unserem Server läuft derselbe Aufbau mit unseren eigenen Namen und Pfaden. Der Putzer hier ist dasselbe Programm, nur Namen und Meldungen sind übersetzt. Mit vLLM lief diese Fassung noch nicht von Anfang bis Ende.

**Nicht geprüft:** andere Modelle, andere vLLM-Fassungen, mehrere Karten je Instanz, mehrere Server und eine SSD statt des Arbeitsspeichers. vLLM hat auch eine Ablage auf der Platte mit fester Obergrenze (`SimpleCPUOffloadConnector`). Die haben wir nicht genommen, weil sie nur einem einzelnen Prozess gehört und einen Neustart nicht übersteht.

## Wieder entfernen

Die Instanzen ohne die Schalter aus Schritt 4 neu starten, dann:

```bash
sudo systemctl stop vllm-kv-store-cleaner
sudo umount /run/vllm-kv-store
sudo rmdir /run/vllm-kv-store
sudo rm -r /opt/vllm-kv-store
```

## Dateien

| Datei | Wofür |
|---|---|
| `kv_store_cleaner.py` | hält Platz im Speicher frei, braucht nur Python selbst |
| `test_kv_store_cleaner.py` | Proben dafür, brauchen weder vLLM noch Grafikkarte noch root |

Lizenz: [Apache 2.0](LICENSE)

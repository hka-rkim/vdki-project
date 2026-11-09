# 07 – Git-Anleitung für das 4er-Team

Ziel: Vier Personen arbeiten gleichzeitig, ohne sich gegenseitig Dateien zu überschreiben, und jeder Stand ist
nachvollziehbar. Diese Anleitung setzt **keine** Git-Erfahrung voraus.

---

## 0. Vorab: Wo liegt der Arbeitsordner? (OneDrive und venv)

**Nicht in OneDrive arbeiten.** Git und OneDrive vertragen sich schlecht: OneDrive synchronisiert den `.git`-Ordner
halbfertig, blockiert Dateien oder liefert „Platzhalter“-Dateien, die Python nicht lesen kann (Fehler
`[Errno 22] Invalid argument`, minutenlanges Hängen). Deshalb:

```
C:\dev\rkim-roboterposen\          <- Arbeitskopie (Git-Repo), NICHT in OneDrive
C:\dev\rkim-roboterposen\.venv\    <- eigene virtuelle Umgebung, NICHT in Git (steht in .gitignore)
OneDrive/…/rkim_daten/             <- gemeinsame Daten (Bilder/Videos/Modelle) – groß, gehören nicht in Git
```
Der Ordner `rkim-roboterposen` aus `KI_Projekt` kann 1:1 dorthin kopiert werden; alle Pfade im Code sind relativ zur Projektwurzel.
Wer die Daten woanders liegen hat: `$env:ROBOTPOSE_DATA_DIR = "D:\rkim_daten"` setzen (siehe `config.py`).

**Zur Frage „alte venvs weiterverwenden?“**
- Die vorhandenen `.venvD`/`.venvS` liegen in OneDrive → langsam/fehleranfällig und enthalten evtl. nicht alle Pakete
  (`opencv-contrib-python`, `pyyaml`). Empfehlung: **eine neue venv pro Rechner und Teammitglied** direkt im Projektordner
  (`.venv`) aus `requirements.txt`. Das dauert einmalig ~5–10 Minuten und garantiert, dass alle dieselben Versionen haben.
- Eine venv ist **nie** Teil des Repos. Jeder legt seine eigene an; `requirements.txt` ist der gemeinsame Nenner.
- Zur Frage „muss `.venv` in die .gitignore, wenn sie außerhalb liegt?“ – Nein, Git sieht nur Dateien *innerhalb* des
  Repo-Ordners. Die Einträge `.venv/`, `.venv*/` in unserer `.gitignore` sind eine **Sicherheitsleine** für den Fall, dass
  jemand die venv doch im Projektordner anlegt (was wir ja empfehlen). Sie kosten nichts.

---

## 1. Einmalige Einrichtung (Person, die das Remote anlegt)

```powershell
# Ordner an den Zielort kopieren, dann:
cd C:\dev\rkim-roboterposen
git init -b main
git add .
git commit -m "Projektgerüst: Struktur, Code, Doku, Konfigurationen"

# Remote auf GitHub/GitLab anlegen (leeres Repo, OHNE README/.gitignore erzeugen lassen), dann:
git remote add origin https://github.com/<org-oder-user>/rkim-roboterposen.git
git push -u origin main

# Entwicklungs-Branch anlegen
git switch -c dev
git push -u origin dev
```

Dann im Web-Interface:
- Die 3 anderen Mitglieder als **Collaborator/Maintainer** einladen.
- **Branch-Schutz für `main`:** Pushes nur über Pull/Merge Request, mind. 1 Review (GitHub: Settings → Branches → Add rule).
- Optional: gleiches für `dev` mit 1 Review.

Git-Identität je Person (einmalig pro Rechner):
```powershell
git config --global user.name "Vorname Nachname"
git config --global user.email "name@h-ka.de"
git config --global core.autocrlf true      # Windows: Zeilenenden sauber halten
git config --global pull.rebase false
```

## 2. Einrichtung bei den anderen drei

```powershell
cd C:\dev
git clone https://github.com/<org>/rkim-roboterposen.git
cd rkim-roboterposen
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
python -m pytest                 # muss grün sein
```
Daten aus dem gemeinsamen Cloud-Ordner nach `data/` kopieren (oder `ROBOTPOSE_DATA_DIR` setzen).

---

## 3. Branch-Modell (einfach und ausreichend für 4 Personen)

```
main   ──●──────────────●──────────────●──>   stabil, nur Meilensteine (M1, M2, …), immer lauffähig
          \            /                      
dev    ────●──●──●──●──●──●──●──●──●──●──>   Integrationsstand, täglich aktuell
             \    /     \      /
feature/…     ●──●       ●──●──●              eine Aufgabe = ein Branch = eine Pull-Request
```

Branch-Namen: `feature/<rolle>-<was>` z. B. `feature/daten-roi-tool`, `feature/teil1-hparam-runde2`,
`feature/teil2-tracking`, `fix/split-leakage`, `docs/ausarbeitung-teil1`.

### Täglicher Arbeitsablauf

```powershell
git switch dev
git pull                                   # aktuellen Stand holen
git switch -c feature/teil2-tracking       # eigenen Branch anlegen

# … arbeiten …
git status                                 # was hat sich geändert?
git add scripts/extract_trajectories.py src/robotpose/motion/tracking.py
git commit -m "Teil 2: Farbmarker-Tracker mit Lückeninterpolation"
git push -u origin feature/teil2-tracking  # erstes Mal; danach nur noch: git push
```
Dann im Web: **Pull Request** `feature/teil2-tracking → dev` anlegen, eine andere Person reviewt (liest den Code,
führt ggf. Tests aus), bei OK **Merge**. Branch danach löschen. Mindestens einmal pro Woche: `dev → main` bei Meilenstein.

### Commit-Nachrichten
Form: `<Bereich>: <was und warum>` – `Teil1: Lernraten-Studie 1e-2…1e-4, 1e-3 gewinnt (val_acc 0.86)`
Klein und oft committen (mehrmals täglich). Ein Commit = eine zusammengehörige Änderung.

---

## 4. Was gehört ins Repo, was nicht?

| Ins Repo (Git) | Nicht ins Repo (Cloud-Ordner / Abgabe-ZIP) |
|---|---|
| Code (`src/`, `scripts/`, `tests/`) | Bilder, Videos (`data/raw`, `roi`, `processed`, `videos`) |
| Konfigurationen (`experiments/configs/*.yaml`) | Modelle (`*.keras`, `*.pkl`) – mehrere MB bis GB |
| Dokumentation (`docs/`, `README`, `ROADMAP`, `EXPERIMENT_LOG`) | virtuelle Umgebungen |
| Manifeste und Splits (`data/manifests/*.csv`, `data/splits/**`) | `__pycache__`, Caches |
| Run-Protokolle: `config.yaml`, `history.csv`, `metrics.json`, PNGs (klein!) | `experiments/runs/**/model.keras` (automatisch ausgeschlossen) |
| kleine Beispielbilder für Doku/Tests (< 500 kB) | große Abbildungen/Videos für die Präsentation |

Die `.gitignore` setzt das bereits um. Prüfen vor dem Commit: `git status` darf keine `.jpg`-Massen oder `.keras` zeigen.
Falls doch einmal etwas Großes committed wurde (vor dem Push): `git rm --cached <datei>` und erneut committen.

**Datenaustausch:** gemeinsamer Cloud-Ordner (OneDrive/Sciebo) mit exakt der Struktur von `data/`. Wer neue Bilder
labelt, lädt `data/roi/...` hoch und committet das aktualisierte `roi_manifest.csv`. Vor einem Trainingslauf: Cloud-Ordner
synchronisieren, `make_split.py` neu ausführen, Split-Namen hochzählen (`v2`), damit Ergebnisse vergleichbar bleiben.

---

## 5. Jupyter-Notebooks und Git (häufigste Konfliktquelle)

Notebooks speichern Ausgaben (Bilder, Tabellen) als Text in der Datei → riesige Diffs und Konflikte, wenn zwei Personen
dasselbe Notebook ausführen.

Regeln:
1. **Outputs vor dem Commit löschen** – automatisch mit `nbstripout` (in `requirements.txt`):
   ```powershell
   nbstripout --install          # einmalig pro Klon; ab jetzt werden Outputs beim Commit entfernt
   ```
   (VS Code: „Clear All Outputs“ geht auch, aber man vergisst es.)
2. **Ein Notebook gehört einer Person.** Gemeinsame Logik wandert nach `src/robotpose/` und wird importiert.
3. Ergebnisse, die in die Ausarbeitung sollen, **als Datei speichern** (`save_to=` in den viz-Funktionen) – nicht im Notebook-Output lassen.

---

## 6. Konflikte lösen (passiert, ist kein Drama)

```powershell
git switch feature/mein-branch
git pull origin dev                       # dev einmischen -> evtl. "CONFLICT (content): ..."
# Datei öffnen, Blöcke zwischen <<<<<<< ======= >>>>>>> bereinigen (VS Code zeigt Buttons "Accept …")
git add <datei>
git commit                                 # Merge abschließen
git push
```
Bei Notebook-Konflikten: eigene Version behalten (`git checkout --ours notebooks/x.ipynb`), Outputs löschen, erneut committen.
Im Zweifel: Kollegin/Kollegen fragen statt raten.

---

## 7. Nützliche Befehle

| Was | Befehl |
|---|---|
| Was habe ich geändert? | `git status`, `git diff` |
| Verlauf ansehen | `git log --oneline --graph --all -20` |
| Letzten Commit korrigieren (nicht gepusht) | `git commit --amend` |
| Datei auf letzten Stand zurücksetzen | `git restore <datei>` |
| Branch wechseln mit ungespeicherten Änderungen | `git stash` → wechseln → `git stash pop` |
| Alles von dev holen | `git switch dev; git pull` |
| Tag für Meilenstein | `git tag -a M2-cnn-fertig -m "…"; git push --tags` |

---

## 8. Abgabe aus Git heraus

1. `main` enthält den finalen Stand (Tag `abgabe`).
2. `git archive --format=zip -o ..\code.zip main` → Code ohne `.git`
3. Modelle aus dem Cloud-Ordner nach `models/` legen, `data/README.md` (Datenverzeichnis-Struktur) prüfen, Ausarbeitung-PDF nach `report/`
4. Alles in `Gruppen_Nr_Nachname1_Nachname2_Nachname3_Nachname4.zip` packen – Checkliste in `docs/08`.

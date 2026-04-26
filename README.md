# Zdrojový kód k diplomové práci Retrospektivní analýza pandemie COVID v ČR

### Autor: Štěpán Pardubický

Repozitář obsahuje Python moduly a Jupyter notebooky použité při analýze, odvození modelu, optimalizaci a simulaci. 

## Struktura

| Složka / soubor | Obsah |
|-----------------|--------|
| `funcs/` | Pomocný Python modul s přepoužitelnou funkcionalitou |
| `data/` | Vstupní datové soubory (např. CSV) pro notebooky a načítání v kódu |
| `notebooks/` | Notebooky pro výpočty a grafy |
| `config/` | Sdílené konstanty |
| `requirements.txt` | Závislosti projektu |

## Prostředí

Doporučený postup (z kořene repozitáře):

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Spuštění

- **Data:** notebooky obvykle počítají se složkou `data/`. Bez odpovídajících souborů nejspíš selže načítání vstupů.
- **Notebooky:** otevřít v Jupyteru / VS Code složku `notebooks/` a spouštět podle potřeby (hlavní výpočty typicky v `notebooks/optimization/`).


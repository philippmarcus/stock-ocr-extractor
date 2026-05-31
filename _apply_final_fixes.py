import csv

INPUT_CSV = r'e:\dev\stock-ocr-extractor\data\breakouts.csv'

with open(INPUT_CSV, newline='', encoding='utf-8') as fh:
    rows = list(csv.DictReader(fh))

final_fixes = {
    493: 'III',   # ILL -> III  (Information Services Group, Nasdaq: III)
    498: 'PI',    # PL  -> PI   (Impinj Inc, Nasdaq: PI)
    586: 'OII',   # OLL -> OII  (Oceaneering International, NYSE: OII)
    695: 'OII',   # OLL -> OII  (Oceaneering International)
    725: 'OI',    # CHAR/0l -> OI  (O-I Glass Inc, NYSE: OI)
    732: 'III',   # ILL -> III  (Information Services Group)
    825: 'SI',    # SL  -> SI   (Silvergate Capital Corporation, NYSE: SI)
}

for idx, new_ticker in final_fixes.items():
    old = rows[idx]['Ticker']
    rows[idx]['Ticker'] = new_ticker
    print(f'Row {idx:>4}: {old!r:8} -> {new_ticker!r}')

with open(INPUT_CSV, 'w', newline='', encoding='utf-8') as fh:
    writer = csv.DictWriter(fh, fieldnames=['Datum', 'Ticker'])
    writer.writeheader()
    writer.writerows(rows)
print('Saved.')

print('\nFinal still-missing (blank Datum or Ticker):')
still = [(i, r) for i, r in enumerate(rows) if not r['Datum'] or not r['Ticker']]
for i, r in still:
    print(f'  row {i:>4}: {r["Datum"] or "?":12} {r["Ticker"] or "?"}')
print(f'\nTotal: {len(still)} missing')

Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd C:\Users\juang\polisci-lit-extractor; .\.venv\Scripts\activate; python pipeline_phd.py"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd C:\Users\juang\polisci-lit-extractor; .\.venv\Scripts\activate; python cosechar_s2.py"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd C:\Users\juang\polisci-lit-extractor; .\.venv\Scripts\activate; python cosechar_arxiv.py"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd C:\Users\juang\polisci-lit-extractor; .\.venv\Scripts\activate; python cosechar_crossref.py"

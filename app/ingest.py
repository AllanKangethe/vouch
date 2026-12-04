import yaml
from pypdf import PdfReader

documents = []

# Read the sources.yaml file 
with open("files/sources.yaml", "r", encoding="utf-8") as f:
    sources = yaml.safe_load(f)


# Loop through the documents in the sources.yaml file 
for source in sources["documents"]:
    filepath = f"files/{source['file']}"
    print(f"Processing {filepath} ...")
    
    reader = PdfReader(filepath)
    
    for index, page in enumerate(reader.pages):
        print(f"Reading page {index + 1} of {len(reader.pages)} ...")
        text = page.extract_text()
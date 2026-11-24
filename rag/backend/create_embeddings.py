import src.env

from src.models import sentence_transformer
from src.filesystem import fs, get_hierarchy
from src.processing import encode
        
    

def main():
    model = sentence_transformer()
    files = get_hierarchy(fs.text_data)
    name = "python_docs_text"
    files.write_parquet(fs.encodings_output / (name + "_hierarchy.parquet"))
    encode(files, name=name, model=model)
    

if __name__ == "__main__":
   main()
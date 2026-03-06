import json
import os
import requests
from bs4 import BeautifulSoup

class Ingester:
    def __init__(self, kb_path="knowledge/knowledge_base.json"):
        self.kb_path = kb_path
        self.knowledge_base = self._load_knowledge_base()

    def _load_knowledge_base(self):
        if not os.path.exists(self.kb_path) or os.stat(self.kb_path).st_size == 0:
            # If knowledge_base.json doesn't exist or is empty, seed it
            try:
                with open("knowledge/seed_papers.json", 'r') as f:
                    seed_data = json.load(f)
                    kb = {"papers": seed_data, "texts": []}
                    with open(self.kb_path, 'w') as out_f:
                        json.dump(kb, out_f, indent=4)
                    return kb
            except FileNotFoundError:
                print("Warning: knowledge/seed_papers.json not found. Starting with empty knowledge base.")
                return {"papers": [], "texts": []}
            except Exception as e:
                print(f"Error loading seed papers: {e}. Starting with empty knowledge base.")
                return {"papers": [], "texts": []}
        else:
            with open(self.kb_path, 'r') as f:
                return json.load(f)

    def _save_knowledge_base(self):
        with open(self.kb_path, 'w') as f:
            json.dump(self.knowledge_base, f, indent=4)

    def ingest_url(self, url: str):
        print(f"Ingesting URL: {url}")
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, 'html.parser')
            # For arXiv, try to extract abstract and title
            if "arxiv.org" in url:
                title = soup.find('h1', class_='title').text.replace('Title:', '').strip() if soup.find('h1', class_='title') else "No Title"
                abstract = soup.find('blockquote', class_='abstract').text.replace('Abstract:', '').strip() if soup.find('blockquote', class_='abstract') else "No Abstract"
                self.knowledge_base["papers"].append({"url": url, "title": title, "abstract": abstract})
            else:
                # For general webpages, extract title and main text content
                title = soup.title.string if soup.title else "No Title"
                paragraphs = soup.find_all('p')
                text_content = ' '.join([p.text for p in paragraphs])
                self.knowledge_base["texts"].append({"url": url, "title": title, "content": text_content[:1000] + '...' if len(text_content) > 1000 else text_content})

            self._save_knowledge_base()
            print(f"Successfully ingested {url}")
        except requests.exceptions.RequestException as e:
            print(f"Error ingesting URL {url}: {e}")
        except Exception as e:
            print(f"An unexpected error occurred: {e}")


    def ingest_text(self, text: str, source: str):
        print(f"Ingesting text from source: {source}")
        self.knowledge_base["texts"].append({"source": source, "content": text})
        self._save_knowledge_base()
        print(f"Successfully ingested text from {source}")

if __name__ == "__main__":
    ingester = Ingester()
    # Example usage:
    # ingester.ingest_url("https://arxiv.org/abs/2305.18706")
    # ingester.ingest_text("This is some sample text about LLM failures.", "manual_input")
    print(json.dumps(ingester.knowledge_base, indent=4))

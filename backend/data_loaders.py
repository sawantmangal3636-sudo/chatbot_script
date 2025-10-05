import requests
from bs4 import BeautifulSoup
import os
import git
import urllib3
from typing import List

# Disable SSL warnings for insecure requests (useful for development/internal sites)
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

def scrape_website(url: str, max_length: int = 500) -> List[str]:
    """Scrape a website and return clean text split into manageable chunks."""
    print(f"🌐 Scraping website: {url}...")
    try:
        response = requests.get(url, verify=False, timeout=10)
        # Raise an exception for bad status codes (4xx or 5xx)
        response.raise_for_status() 
        
        soup = BeautifulSoup(response.text, "html.parser")

        # Extract text from common content tags (e.g., paragraphs, list items)
        content_tags = soup.find_all(["p", "li", "h1", "h2", "h3"])
        text = " ".join(s.get_text(" ", strip=True) for s in content_tags)
        
        # Simple chunking for embeddings
        # Filters out empty or whitespace-only chunks
        chunks = [
            text[i:i+max_length] 
            for i in range(0, len(text), max_length) 
            if text[i:i+max_length].strip()
        ]
        print(f"✅ Successfully scraped {len(chunks)} chunks from {url}.")
        return chunks
        
    except requests.exceptions.HTTPError as errh:
        print(f"❌ HTTP Error scraping {url}: {errh}")
    except requests.exceptions.ConnectionError as errc:
        print(f"❌ Error Connecting to {url}: {errc}")
    except requests.exceptions.Timeout as errt:
        print(f"❌ Timeout Error scraping {url}: {errt}")
    except Exception as e:
        print(f"❌ General Error scraping {url}: {e}")
        
    return []

def clone_github_repo(repo_url: str, local_dir: str = "repo_data") -> List[str]:
    """Clone or update a GitHub repo locally and return text content from relevant files."""
    print(f"🐙 Cloning/Updating repo: {repo_url} into {local_dir}...")
    try:
        if not os.path.exists(local_dir):
            # Clone the repository if the directory doesn't exist
            git.Repo.clone_from(repo_url, local_dir)
            print(f"✅ Cloned repository into {local_dir}.")
        else:
            # Update the repository if the directory exists
            repo = git.Repo(local_dir)
            repo.remotes.origin.pull()
            print(f"✅ Repository updated successfully.")

        texts = []
        # Walk through the directory to read files
        for root, _, files in os.walk(local_dir):
            for file in files:
                # Only read files that are typically documentation or text-based
                if file.endswith((".md", ".txt", ".json", ".yaml", ".rst")):
                    path = os.path.join(root, file)
                    try:
                        with open(path, "r", encoding="utf-8", errors="ignore") as f:
                            texts.append(f.read())
                    except Exception as fe:
                        print(f"⚠️ Warning: Could not read file {path}: {fe}")
        
        print(f"✅ Extracted text from {len(texts)} files in the repository.")
        return texts
        
    except git.GitCommandError as ge:
        print(f"❌ Git Error cloning/updating repo {repo_url}: {ge}")
    except Exception as e:
        print(f"❌ General Error with repo {repo_url}: {e}")
        
    return []

if __name__ == '__main__':
    print("--- DATA LOADERS TEST ---")
    
    # Example 1: Scrape a website (replace with a real URL)
    WEBSITE_URL = "https://www.example.com" 
    web_chunks = scrape_website(WEBSITE_URL)
    # print(f"Web Chunks (first 3): {web_chunks[:3]}\n")

    # Example 2: Clone/Update a GitHub repository (replace with a real repo)
    REPO_URL = "https://github.com/some-user/some-repo" 
    REPO_DIR = "repo_data_test"
    repo_texts = clone_github_repo(REPO_URL, REPO_DIR)
    # print(f"Repo Texts (first file): {repo_texts[0][:500]}...\n" if repo_texts else "No repo texts found.")

    # Clean up test directory (optional)
    # if os.path.exists(REPO_DIR):
    #     import shutil
    #     shutil.rmtree(REPO_DIR)
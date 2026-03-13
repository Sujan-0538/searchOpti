
try:
    import chromadb
    import sentence_transformers
    print("Imports successful")
except ImportError as e:
    print(f"Import failed: {e}")

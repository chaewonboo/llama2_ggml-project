from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
import time
#from langchain_community.document_loaders import PyPDFLoader
#from langchain_community.document_loaders import DirectoryLoader
#from langchain_community.embeddings import HuggingFaceEmbeddings
#from langchain_community.vectorstores import FAISS


DATA_PATH = "data/"
DB_FAISS_PATH = "vectorstores/db_faiss"

# Create Vector DataBase
def create_vector_db():
    start = time.time()
    loader = DirectoryLoader(DATA_PATH, glob='*.pdf', loader_cls=PyPDFLoader)
    # loader = DirectoryLoader(DATA_PATH, glob='*.pdf', loader_cls=PyPDFLoader)
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size = 500, chunk_overlap = 50)
    texts = text_splitter.split_documents(documents)
    
    # kwargs = keyworkds Arguments : dictionarty = {"keywords" : "value"}
    embeddings = HuggingFaceEmbeddings(model_name = 'sentence-transformers/all-MiniLM-L6-v2',
                                       model_kwargs = {'device': 'cpu'})
    
    # All vector value save Database
    db = FAISS.from_documents(texts, embeddings)
    db.save_local(DB_FAISS_PATH)
    end = time.time()
    print(f"{end - start:.5f} seconds")
    
if __name__ == '__main__':
    create_vector_db()
    
    
    
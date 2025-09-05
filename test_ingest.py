'''
사용자가 원하는 PDF Data에 대한 전처리 python file
text splitter, document loader, embedding vector, vector db Import 필요 
'''

# RecursiveCharacterTextSplitter는 Langchain Library로 Chunk가 충분히 작아질 때까지 다른 문자로 분할하려고 시도함
# e.g., text="this is a pice of text." 라면 문장 속 모든 단어가 split 할 때까지 반복 
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS

# PDF files를 저장할 경로를 지정
DATA_PATH = "data/"
# PDF files로 부터 생성된 Vector 값이 저장될 Vector DB 생성 (Faiss-cpu)
DB_FAISS_PATH = "vectorstores/db_faiss"

# Create Vector DataBase
def create_vector_db():
    # PDF가 저장된 Folder로 부터 불러올 PDF 지정
    # 여러개를 불러오는것 보다 하나만 불러서 Vector화 하는게 더 좋은 성능을 보임
    loader = DirectoryLoader(DATA_PATH, glob='OpenLDAP-2.6-Admin-Guide.pdf', loader_cls=PyPDFLoader)
    # loader = DirectoryLoader(DATA_PATH, glob='*.pdf', loader_cls=PyPDFLoader)
    documents = loader.load()
    # 답변을 세밀하게 보는 경우 작은 Chunk size를 사용, 전체적으로 보고 싶으면 큰 크기의 Chunk 사용
    # 코드 or HTML 같은 구조화된 파일의 경우 더 큰 Chnk size를 사용하는게 좋음
    # 소설이나 뉴스 기사와 같이 Text의 구조가 덜한 경우 더 작은 Chunk 사용하는게 좋음
    text_splitter = RecursiveCharacterTextSplitter(chunk_size = 500, chunk_overlap = 50)
    texts = text_splitter.split_documents(documents)
    
    # kwargs = keyworkds Arguments : dictionarty = {"keywords" : "value"}
    embeddings = HuggingFaceEmbeddings(model_name = 'sentence-transformers/all-MiniLM-L6-v2',
                                       model_kwargs = {'device': 'cpu'})
    
    # All vector value save Database
    db = FAISS.from_documents(texts, embeddings)
    db.save_local(DB_FAISS_PATH)
    
if __name__ == '__main__':
    create_vector_db()
    
    
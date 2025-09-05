from langchain import PromptTemplate
from langchain.embeddings import HuggingFaceEmbeddings
#from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
#from langchain_community.vectorstores import FAISS
from langchain.llms import CTransformers
#from langchain_community.llms import CTransformers
from langchain.chains import RetrievalQA
import chainlit as cl

# all Our PDF Vector stores
DB_FAISS_PATH = "vectorstores/db_faiss"

custom_prompt_template = """
DSmentoring Custom Prompt Template 를 생성
Context: {context}
Question: {question}
"""

# Prompt template for QA retrieval(검색) for each vector stores
# context = power of knowledge base that embedding vector
# question = user input question
def set_custom_prompt():
    prompt = PromptTemplate(template = custom_prompt_template, input_variables=["context", "question"])
    return prompt

# llama2의 7백만 parameter를 가진 ggml(cpu) version을 사용
# max_new_token = 512 : Model이 생성할 수 있는 최대의 Token 수를 512이로 결정 (Text의 최대 길이 설정)
# C or C++ Fast model로 짜여진 인공지능 Model을 Python으로 대응 = CTransformer
'''
temperature = 0.5 : 생성된 텍스트의 다양성과 예측 가능성 조절하는데 사용함. 
0.5는 상대적으로 보수적인 Text생성 및 반복적이지 않게 하는 중간수준의 다양성 의미.
Temperature가 낮을 수록 더 확신 있는, 예측 가능한 Text를 생성
Temperature가 높을 수록 더 창의적이고 예측 불가능한 Text를 생성 
'''
def load_llm():
    llm = CTransformers(
        model = "llama-2-7b-chat.ggmlv3.q8_0.bin",
        model_type = "llama",
        max_new_tokens = 512,
        temperature = 0.5
    )
    return llm

# Vector Store 검색용 DB 
# chain_type -> 문서를 LLM의 Context창에 어떻게 전달할 지 고르는 방식 e.g., stuff, map-reduce, refine 이 대표
# chain_type = "stuff" -> load_summarize_chain을 사용할 때, StuffDocumentsChain을 사용
# Stuff 단순히 모든 문서를 단일 Prompt로 넣는 방식 (가장 간단한 접근 방법)
# retriever -> 사용자로부터 받은 Query를 해석하여 그와 관련이 있는 문서를 찾아와서(retrieve) 반환하는 interface
# as_retriveer -> search_kwargs = {'k': 3} 가장 관련있는(상위 결과문) 문서 3개를 찾아서 가져오란 의미 (많을수록 참조하는 문서 증가)
# 상위 k개를 나타냄, e.g., k-mean 알고리즘
# return_source_documents = True, 이걸 하면 우리가 학습시킨 document기준으로만 나옴
# return_source_documents = False, llama2가 기존에 가지고있던 Basic Knowledge로만 학습
def retrieval_qa_chain(llm, prompt, db):
    qa_chain = RetrievalQA.from_chain_type(
        llm = llm,
        chain_type = "stuff",
        retriever = db.as_retriever(search_kwargs = {'k': 2}),
        return_source_documents = True,
        chain_type_kwargs = {'prompt': prompt}
    )
    return qa_chain

# Combine All function
def qa_bot():
    embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2',
                                       model_kwargs={'device': 'cpu'})
    db = FAISS.load_local(DB_FAISS_PATH, embeddings)
    llm = load_llm()
    qa_prompt = set_custom_prompt()
    qa = retrieval_qa_chain(llm, qa_prompt, db)
    return qa

def final_result(query):
    qa_result = qa_bot()
    response = qa_result({'query': query})
    return response


## Chainlit UI##
@cl.on_chat_start
async def start():
    chain = qa_bot()
    msg = cl.Message(content = "Starting DSmentoring ChatBot...")
    await msg.send()
    msg.content = "DSmetoring LDAP ChatBot Test입니다.\n\n 현재 학습에 사용된 PDF 공식문서는 아래와 같습니다.\n\
            0. ChakanLDAP_관리자_가이드_v4.5.0\n\
                OpenDJ-4.5.0-Man-Pages\n\
                    OpenLDAP-2.6-Admin-Guide\n\
                        PingDirectory-6.0.1.2-Directory-Server-Administration-Guide\nPingDirectory-6.0.1.2-Identity-Access-API-Guide\nPingDirectory-6.0.1.2-Security-Guide\n\
                            UnboundID-5.2.0.4-Data-Store-Administration-Guide\nUnboundID-5.2.0.4-Security-Guide"
    await msg.update()
    cl.user_session.set("chain", chain)
    

@cl.on_message
async def main(message):
    chain = cl.user_session.get("chain")
    cb = cl.AsyncLangchainCallbackHandler(
        stream_final_answer=True, 
        answer_prefix_tokens=["FINAL", "ANSWER"]
    )
    cb.answer_reached = True
    res = await chain.acall(message.content, callbacks=[cb])
    answer = res["result"]
    source_documents = res["source_documents"]
    
    text_elements = []  # type: list[cl.Text]

    if source_documents:
        sources_info = [
            f"Source: {doc.metadata['source']}, Page: {doc.metadata['page']}" for doc in source_documents
        ]  # 'source'와 'page' 값 모두를 문자열로 포맷팅하여 리스트에 추가
        sources_str = "\n".join(sources_info)  # 포맷팅된 문자열들을 줄바꿈으로 결합
        answer += f"\nSources:\n{sources_str}"  # 최종 문자열을 answer에 추가
    else:
        answer += "\nNo sources found"

    await cl.Message(content=answer, elements=text_elements).send()
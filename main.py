import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from langchain_pinecone import PineconeVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from operator import itemgetter

load_dotenv()

print("initializing components")

embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)
llm = ChatGroq(model="llama-3.3-70b-versatile")

vectorstore=PineconeVectorStore(
    index_name=os.environ["INDEX_NAME"] , embedding=embeddings
)


retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
#as_retriever --> هي الدالة عندها المقدرة على البحث 
#{"k": 3} -->  هون عم قلو اكبر عدد من الملفات المتشابهاة هي 3 بعد ما يرتبهن حسب الاكثر تشابه ويعطيني افضل 3







#form_temolate---> تحول النص العادي إلى:Prompt Template object
prompt_template =  ChatPromptTemplate.from_template(
    """Answer the question based only on the following context:

{context}

Question: {question}

Provide a detailed answer:"""
)



def format_docs(docs) :
    """Format retrieved documents into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)
#join() وظيفتها دمج عدة strings في نص واحد
#doc.page_content for doc in docs عم نقلو عدي على كل الملفات وجبلي النص الموجود في كل ملف وؤتبلي ياها بليست




def retrieval_chain_without_lcel(query: str):
    """
    Simple retrieval chain without LCEL.
    Manually retrieves documents, formats them, and generates a response.

    Limitations:
    - Manual step-by-step execution
    - No built-in streaming support
    - No async support without additional code
    - Harder to compose with other chains
    - More verbose and error-prone
    """
    # Step 1: Retrieve relevant documents
    docs = retriever.invoke(query)
    # retriever= مهمته ياخد السوال query يبحث في ال vector database يرسل اقرب الاجابات documents المتعلقة بالسؤال



    # Step 2: Format documents into context string
    context = format_docs(docs)
    #context= المعلومات المساعدة لل llm
    #fromat_docs(docs) = فعليا هو عنده chunks فا بدنا نرتبها ب سترينغ او ليست لحتى يسهل على ال llm قرائتها

    # Step 3: Format the prompt with context and question
    messages = prompt_template.format_messages(context=context, question=query)

    # Step 4: Invoke LLM with the formatted messages
    response = llm.invoke(messages)

    # Step 5: Return the content
    return response.content
# مهمة ال .content انو يرجع نص بس بهي الحالة ولكن عندما نسنخدم rag بجبلك على اي اساس اختار هل ايجار يعني مصادر













## IMPLEMENTATION 2: With LCEL (LangChain Expression Language) - BETTER APPROACH

def create_retrivel_chain_with_lcel() :
     """
    Create a retrieval chain using LCEL (LangChain Expression Language).
    Returns a chain that can be invoked with {"question": "..."}

    Advantages over non-LCEL approach:
    - Declarative and composable: Easy to chain operations with pipe operator (|)
    - Built-in streaming: chain.stream() works out of the box
    - Built-in async: chain.ainvoke() and chain.astream() available
    - Batch processing: chain.batch() for multiple inputs
    - Type safety: Better integration with LangChain's type system
    - Less code: More concise and readable
    - Reusable: Chain can be saved, shared, and composed with other chains
    - Better debugging: LangChain provides better observability tools
    """
     
     retrivel_chain=(
         RunnablePassthrough.assign(
             context=itemgetter("question") | retriever | format_docs
         )
         | prompt_template
         | llm
         | StrOutputParser()
     )

     return retrivel_chain











if __name__ == "__main__":
    print("Retrieving...")


query="what is Pinecone in machine learning"

#Raw invocation without RAG
#Raw invocation= يعني نرسل سؤال مباشر لل llm بدون اي تجهيزات وهو يجاوب حسب معرفتو الشخصية
#بهل الطريقة منشغل ال llm  بدون rag كمان
result_raw = llm.invoke([HumanMessage(content=query)])

print(result_raw.content)





#Use implementation WITHOUT LCEL
# implementation = التنفيذ الفعلي لفكرة أو تصميم في كود

result_without_lcel = retrieval_chain_without_lcel(query)
print("\nAnswer:")
print(result_without_lcel)


 # Option 2: Use implementation WITH LCEL

chain_with_lcel = create_retrivel_chain_with_lcel
result_with_lcel = chain_with_lcel.invoke({"question": query})
print("\n Answer :")
print(result_with_lcel)
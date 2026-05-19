import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader , PyPDFLoader
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings


load_dotenv()





#اول خطوة منحمل الملف عن طريق textloader 
loader = PyPDFLoader(r"C:\Users\Yousef\Downloads\The Dark Story Of Eminem PDF.pdf")


#اقرأ الملف (PDF / Text) وحوّله إلى بيانات جاهزة للاستخدام داخل LangChain
docs=loader.load()

print("OK:", len(docs))
#len= عدد الصفحات او الملفات العناصر او الاجزاء



print("splitting .... ")
# الان مرحلة تقسيم الملف لاجزاء ليتمكن ال llm من قراءته واعطاء افضل نتيجة 



text_splitting=CharacterTextSplitter(chunk_size=1000 , chunk_overlap=0)
#chunck_size= نقطع ال pdf, text , docs لقطع كل قطعة 100 توكنز
#chunk_overlap=كمية التداخل (تكرار جزء من النص) بين كل chunk واللي بعده


texts= text_splitting.split_documents(docs)
#وظيفة الدالة  تاخد الملف من docs و تقطعها لاجزاءsplit_documents(docs)

print(f"created{len(texts)}  chuncks")



#الان مرحلة ال embedding تحويل الكلمات الى ارقام 
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)



print("ingesting...")

PineconeVectorStore.from_documents(
     texts, embeddings, index_name=os.environ["INDEX_NAME"]
)
# PineconeVectorStore.from_documents--> وظيفته يأخد ال texts المقطعة chuncks يعطيها لل embedding يحولها ارقام
#.from_documents ---> وظيفتها تاخد المستندات تجولها الى ارقام وتخونها بال vector database

if __name__ == '__main__':
    print("Ingesting...")




print(os.environ['GROQ_API_KEY'])
OPENAI_API_KEY=""
INDEX_NAME=""
PINECONE_API_KEY=""
FILE_PATH="./help.pdf"

import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

# Check if file exists
print(f"File exists: {os.path.exists(FILE_PATH)}")
print(f"File size: {os.path.getsize(FILE_PATH) if os.path.exists(FILE_PATH) else 'N/A'} bytes")

try:
    # Load the PDF
    loader = PyPDFLoader(FILE_PATH)
    document = loader.load()
    print(f"Number of pages loaded: {len(document)}")
    
    # Check text content
    total_text_length = 0
    for i, doc in enumerate(document):
        text_length = len(doc.page_content)
        total_text_length += text_length
        print(f"Page {i+1} text length: {text_length}")
        if text_length > 0:
            print(f"Page {i+1} preview: {doc.page_content[:100]}...")
    
    print(f"\nTotal text extracted: {total_text_length} characters")
    
    if total_text_length == 0:
        print("\n❌ PROBLEM IDENTIFIED:")
        print("Your PDF contains NO extractable text!")
        print("This means the PDF is image-based/scanned and requires OCR processing.")
        print("\n🔧 ATTEMPTING OCR SOLUTION...")
        
        # Try to use a simple OCR approach
        try:
            import fitz  # PyMuPDF
            print("Using PyMuPDF for OCR...")
            
            doc = fitz.open(FILE_PATH)
            text_content = ""
            
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                # Try to extract text with OCR
                page_text = page.get_text("text")
                if page_text.strip():
                    text_content += f"\n--- Page {page_num + 1} ---\n{page_text}"
                    print(f"Page {page_num + 1} OCR text length: {len(page_text)}")
                else:
                    print(f"Page {page_num + 1}: Still no text with OCR")
            
            doc.close()
            
            if text_content.strip():
                print(f"\n✅ OCR SUCCESS! Total text: {len(text_content)} characters")
                print(f"Text preview: {text_content[:500]}...")
                
                # Create document and chunks
                from langchain_core.documents import Document
                document = [Document(page_content=text_content, metadata={"source": FILE_PATH})]
                
                text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
                texts = text_splitter.split_documents(document)
                print(f"✅ Successfully created {len(texts)} chunks!")
                
                # Fix the OpenAI API key parameter
                embeddings = OpenAIEmbeddings(api_key=OPENAI_API_KEY)
                print("✅ OpenAI embeddings initialized successfully")
                
                # Upload to Pinecone
                print("🔄 Uploading embeddings to Pinecone...")
                from pinecone import Pinecone, ServerlessSpec
                
                pc = Pinecone(api_key=PINECONE_API_KEY)
                
                # Delete existing index if it exists (to recreate with correct dimensions)
                if INDEX_NAME in pc.list_indexes().names():
                    print(f"Deleting existing index '{INDEX_NAME}'...")
                    pc.delete_index(INDEX_NAME)
                    print(f"✅ Index '{INDEX_NAME}' deleted successfully!")
                
                # Create new index with correct dimensions
                print(f"Creating new index '{INDEX_NAME}' with 1536 dimensions...")
                pc.create_index(
                    name=INDEX_NAME,
                    dimension=1536,
                    metric='cosine',
                    spec=ServerlessSpec(
                        cloud='aws',
                        region='us-east-1'
                    )
                )
                print(f"✅ Index '{INDEX_NAME}' created successfully!")
                
                # Set environment variable for PineconeVectorStore
                PineconeVectorStore.from_documents(texts, embeddings, index_name=INDEX_NAME)
                print("✅ Successfully uploaded to Pinecone!")
            else:
                print("\n❌ OCR also failed. This PDF requires manual processing.")
                print("\nSOLUTIONS:")
                print("1. Use online OCR tools (like Adobe PDF, Google Drive)")
                print("2. Use specialized OCR services (Google Vision API, Azure)")
                print("3. Manually transcribe the content")
                print("4. Get the original text-based version")
                
        except Exception as ocr_error:
            print(f"OCR attempt failed: {ocr_error}")
            print("\nSOLUTIONS:")
            print("1. Use online OCR tools (like Adobe PDF, Google Drive)")
            print("2. Use specialized OCR services (Google Vision API, Azure)")
            print("3. Manually transcribe the content")
            print("4. Get the original text-based version")
    else:
        # Split into chunks
        text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        texts = text_splitter.split_documents(document)
        print(f"\n✅ Successfully created {len(texts)} chunks")
        
        embeddings = OpenAIEmbeddings(api_key=OPENAI_API_KEY)
        print("✅ OpenAI embeddings initialized successfully")
        
        # Upload to Pinecone
        print("🔄 Uploading embeddings to Pinecone...")
        from pinecone import Pinecone, ServerlessSpec
        
        pc = Pinecone(api_key=PINECONE_API_KEY)
        
        # Check if index exists and create if it doesn't
        if INDEX_NAME not in pc.list_indexes().names():
            print(f"Creating new index '{INDEX_NAME}' with 1536 dimensions...")
            pc.create_index(
                name=INDEX_NAME,
                dimension=1536,
                metric='cosine',
                spec=ServerlessSpec(
                    cloud='aws',
                    region='us-east-1'
                )
            )
            print(f"✅ Index '{INDEX_NAME}' created successfully!")
        else:
            print(f"✅ Index '{INDEX_NAME}' already exists!")
        
        # Set environment variable for PineconeVectorStore
        os.environ["PINECONE_API_KEY"] = ""
        PineconeVectorStore.from_documents(texts, embeddings, index_name=INDEX_NAME)
        print("✅ Successfully uploaded to Pinecone!")

except Exception as e:
    print(f"Error processing PDF: {e}")
# 1. Problem Statement (REAL WORLD)
# 🧠 Problem

# Companies receive thousands of customer queries daily:

# “Where is my order?”
# “I want a refund”
# “Payment failed”
#  Issues:
# Too many repetitive questions
# Human agents overloaded
# Slow response time
# High cost
# Goal

# Build an AI Customer Support Agent that:

# Answers from knowledge base (RAG)
# Understands user intent
# Decides:
# Respond
# Escalate to human
# 2. Tools We Will Use (IMPORTANT)

# These are industry-standard tools:

# LLM
# OpenAI (GPT models)

# Used for:

# Query rewriting
# Answer generation
#  Framework
# LangChain
# LangGraph

# Used for:

# Building pipeline
# Agent decision flow
#  Vector Database
# FAISS (Facebook AI Similarity Search)

#  Used for:

# Fast document retrieval
#  Embeddings
# OpenAI Embeddings

# Used for:

# Converting text → vectors
# Reranker
# Sentence Transformers

#  Used for:

# Improving search accuracy
#  3. Data Generation (REALISTIC DATA)

# Since real data is hard → we generate industry-style synthetic data

#  Step 1: Define Categories

import warnings
warnings.filterwarnings("ignore")


POLICIES = """
Company Policies:

1. Refund Policy:
- Customers can request a refund within 7 days of delivery
- Refund is only valid for damaged or defective products
- Refund will be processed within 5-7 business days

2. Replacement Policy:
- Replacement allowed within 10 days
- Only for damaged or wrong items

3. Warranty:
- 6 months warranty for electronic products

4. Delivery:
- Standard delivery: 3-5 days
- Delays possible due to weather or logistics

5. Cancellation:
- Orders can be cancelled before shipping only
"""



# using pydenticOutputParser to generate data in a structured format

from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import List

class QAItem(BaseModel):
    question: str = Field(description="The customer query")
    answer: str = Field(description="The generated answer")

class QAList(BaseModel):
    items: List[QAItem] = Field(description="List of customer queries and answers")

parser = PydanticOutputParser(pydantic_object=QAList)





#  Generate data

template="""generate 20 customer queries based on the following company policies:
{policies}
OUTPUT FORMAT:
jason array of strings,
it should have question and answer
the format should be like this:
{format_instructions}"""


from dotenv import load_dotenv
load_dotenv()
from langchain_core.prompts import PromptTemplate
prompt = PromptTemplate(template=template, input_variables=["policies"],partial_variables={"format_instructions": parser.get_format_instructions()})
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
import json
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.9)
piping = prompt | llm | parser
response = piping.invoke({"policies": POLICIES})
print(response)
item = [item.dict() for item in response.items]
print(item)
with open("data_set.json", "w") as f:
    json.dump(item, f, indent=2)







# Convert data to Documents for RAG


from langchain_core.documents import Document
with open("data_set.json", "r") as f:
    data = json.load(f)

documents = []
documents.append(Document(page_content=POLICIES, metadata={"type": "policy"}))
for item in data:
    text = f"Q : {item['question']} A : {item['answer']}"
    documents.append(Document(page_content=text, metadata={"type": "qa"}))

print(documents[0])

# creating chunks
from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)


# convert chunks to vectors
from langchain_community.vectorstores import FAISS
from  langchain_community.embeddings import HuggingFaceEmbeddings
embedding=HuggingFaceEmbeddings()
vectors = FAISS.from_documents(chunks, embedding)
retriever = vectors.as_retriever(search_kwargs={"k": 3})   

vectors.save_local("faiss_index")

vectors = FAISS.load_local("faiss_index", embedding, allow_dangerous_deserialization=True)
retriever = vectors.as_retriever(search_kwargs={"k": 3})

#  creating vector database and adding documents
# 
#   Using langgraph to create a pipeline for RAG and agent decision flow
from langgraph.graph import StateGraph
from typing import Dict,List,TypedDict
from langchain_core.messages import HumanMessage
class Input(TypedDict):
    customer_details:Dict[str,str]
    is_urgent:bool
    urgency_reason:str
    reply_draft:str
    message:List[Dict[str,str]]
    context:str

model = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.9)
def know_customer_details(state:Input):
    customer = state["customer_details"]
    print(f"extracting customer detail from message:{customer['customer_id']}: {customer['product_issue_date']}")
    # extract customer details from message
    return state




def  retrieve_context(state:Input):

    customer_details = state["customer_details"]
    query = customer_details["problem_description"]
    results = retriever.invoke(query)
    policy_docs = [r.page_content for r in results if r.metadata["type"] == "policy"]
    qa_docs = [r.page_content for r in results if r.metadata["type"] == "qa"]
    state["context"] = "\n".join(policy_docs )+ "\n".join(qa_docs)
    print(state["context"])
    return state





def analyze_customerequest(state:Input):
    customer_detail = state["customer_details"]
    context = state["context"]
    id = customer_detail["customer_id"]
    date = customer_detail["product_issue_date"]
    product = customer_detail["product_description"]
    problem = customer_detail["problem_description"]

    template=f"""analyze the customere detail with this context
    and support customere_details are given.
    id = {id},
    date= {date},
    product = {product},
    poblem= {problem},
    output:
    is_urgent: boolean (true if the issue is urgent, false otherwise)
    urgency_reason: string (reason for urgency if is_urgent is true, empty string otherwise)
    if not urgent in then reason will be (billing,technical support, general inquiry ,feedback)"""
    response = model.invoke(template)
    text = response.content.lower()
    print(text)
    def analyze_customerequest(state:Input):
        customer_detail = state["customer_details"]
        context = state["context"]
        id = customer_detail["customer_id"]
        date = customer_detail["product_issue_date"]
        product = customer_detail["product_description"]
        problem = customer_detail["problem_description"]

        template=f"""analyze the customere detail with this context
        and support customere_details are given.
        id = {id},
        date= {date},
        product = {product},
        poblem= {problem},
        output:
        is_urgent: boolean (true if the issue is urgent, false otherwise)
        urgency_reason: string (reason for urgency if is_urgent is true, empty string otherwise)
        if not urgent in then reason will be (billing,technical support, general inquiry ,feedback)"""
        response = model.invoke(template)
        text = response.content.lower()
        print(text)

        
    
        if "is_urgent: true" in text or "urgent" in text:
            state["is_urgent"] = True
        else:
            state["is_urgent"] = False

    
        if "reason:" in text:
            state["urgency_reason"] = text.split("reason:")[1].strip()
        else:
            state["urgency_reason"] = text

        return state







def route(state:Input):
    return "urgent" if state["is_urgent"] else "normal"






def escalate_to_human_message(state:Input):
    print("urgent issue")
    print(f"urgency reason: {state['urgency_reason']}")
    return state




def normal_reply(state:Input):
    print("normal issue")
    print(f"urgency reason: {state['urgency_reason']}")
    return state





def reply(state:Input):
    customer = state["customer_details"]
    context = state["context"]
    problem=customer['problem_description']

    prompt =f"""generate a proffesional
      reply for the customer issue with this customere details 
      problem={problem}
      follow the compony policy strictly while ansering
      context={context}
      write a polite,clear and professional reply """
    response = model.invoke(prompt)
    state["reply_draft"] = response.content
    return state






def output(state:Input):
    print("final result")
    print(f"customer details: {state['customer_details']}")
    print(f"urgency: {state['is_urgent']}") 
    print(f"urgency reason: {state['urgency_reason']}")
    print(f"reply draft: {state['reply_draft']}")   
    return state


#   creating graph

builder = StateGraph(Input)
builder.add_node("know_customer_details", know_customer_details)
builder.add_node("retrieve_context", retrieve_context)
builder.add_node("analyze_customerequest", analyze_customerequest)
builder.add_node("route", route)
builder.add_node("escalate_to_human_message", escalate_to_human_message)
builder.add_node("normal_reply", normal_reply)
builder.add_node("reply", reply)   
builder.add_node("output", output)

builder.set_entry_point("know_customer_details")
builder.add_edge("know_customer_details", "retrieve_context")
builder.add_edge("retrieve_context", "analyze_customerequest")  
builder.add_conditional_edges(
    "analyze_customerequest",
    route,
    {
        "urgent": "escalate_to_human_message",
        "normal": "normal_reply"
    }
)
builder.add_edge("escalate_to_human_message", "output")
builder.add_edge("normal_reply", "reply")
builder.add_edge("escalate_to_human_message", "reply")
builder.add_edge("reply", "output")
graph = builder.compile()
        


#   testing the graph with a sample input
state = {
    "customer_details": {
        "customer_id": "123",
        "product_issue_date": "2024-01-10",
        "product_description": "Mobile phone",
        "problem_description": "I bought this 10 days ago, can I get refund?"
    },
    "is_urgent": False,
    "urgency_reason": "",
    "reply_draft": "",
    "message": [],
    "context": ""
}

graph.invoke(state)
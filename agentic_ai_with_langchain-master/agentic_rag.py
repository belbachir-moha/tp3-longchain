from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from dotenv.ipython import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_core.tools import tool
from langchain.messages import HumanMessage
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_core.tools import create_retriever_tool

load_dotenv(override=True)

texts = [
    "Je m'appelle Mohamed Belbachir, j'ai 22 ans et je suis étudiant en informatique spécialisé en développement logiciel.",
    "Je suis actuellement stagiaire en développement web, où je participe à la conception et à la réalisation d'applications avec des technologies modernes comme Laravel et JavaScript.",
    "Je développe des applications web dynamiques en utilisant React et Node.js, en mettant l’accent sur la performance et l’expérience utilisateur.",
    "Je travaille également sur des projets personnels, notamment une plateforme de gestion en ligne permettant de faciliter l’organisation des entreprises.",
    "Passionné par le développement informatique, j’aime relever des défis techniques, créer des solutions innovantes et améliorer continuellement mes compétences",
    "Passionné par le développement, j’aime concevoir des applications modernes, optimiser les performances et apprendre de nouvelles technologies pour améliorer mes compétences..",
    "e maîtrise le développement frontend et backend, ainsi que la création d’applications responsives et performantes."
]

embedding_model = OpenAIEmbeddings()
vectorstore = Chroma.from_texts(
    chunks= texts,
    collection_name="cv_tformation",
    embedding=embedding_model

)
retriever= vector_store.as_retriever()

retriever_tool = create_retriever_tool(

    retriever=retriever,
    name="cv_tool",
    description="get information about me ",

)    

@tool
def get_employee_info(name: str) :
    """
    Get information about a given employee (name, salary, seniority)
    """
    print("get_employee_info tool invoked")
   
    return {"name": name, "salary": "12000", "seniority": "5"}
@tool
def send_email(email:str, subject:str, content:str):
    """
    Send an email with subject and content
    """
    
    print(f"sending email to {email}, subject :{subject},content :{content}")
    return f"Email succesfully sent to {email} with subject {subject} and content {content}"

llm=ChatOpenAI(model="gpt-4o", temperature=0)
agent = create_agent(
    model=llm,
    tools=[get_employee_info, send_email,retriever_tool],
    system_prompt="answer to user query using provided tools"
)
#resp=agent.invoke(
# input={"messages": [HumanMessage("c'est quoi le salaire de John Doe ?")]})
#print(resp['messages'][-1].content)
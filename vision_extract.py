import fitz
import base64
from time import perf_counter
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

load_dotenv()


class Fields(BaseModel):
    p1_sla: str
    p2_sla: str
    recovery_code: str
    backup_retention: str
    approval: str


llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    temperature=0
)

content = [{
    "type": "text",
    "text": "Extract the five requested fields from these pages."
}]

start = perf_counter()

for page in fitz.open("complex_support.pdf"):
    image = page.get_pixmap(dpi=150).tobytes("png")
    encoded = base64.b64encode(image).decode()

    content.append({
        "type": "image_url",
        "image_url": f"data:image/png;base64,{encoded}"
    })

result = llm.with_structured_output(
    Fields,
    include_raw=True
).invoke([HumanMessage(content=content)])

fields = result["parsed"]

print(fields.model_dump())
print("Latency:", perf_counter() - start)
print("Token usage:", result["raw"].usage_metadata)

expected = {
    "p1_sla": "15 minutes",
    "p2_sla": "2 hours",
    "recovery_code": "REC-7842",
    "backup_retention": "45 days",
    "approval": "manager approval"
}

correct = sum(
    str(getattr(fields, key)).strip().lower() == value.lower()
    for key, value in expected.items()
)

print("Accuracy:", correct / 5 * 100)
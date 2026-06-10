from pydantic import BaseModel,Field
from typing import Literal,Annotated

class salary_input(BaseModel):

    age:Annotated[int,Field(...,gt = 18,lt=100,description="age of employ")]
    Gender:Annotated[Literal['male','female'],Field(...,description="male or female")]
    Education_Level:Annotated[str,Field(...,min_length=2,max_length=30,description="Education Level")]
    job_title:Annotated[str,Field(...,min_length=2,max_length=50,description="Job Title")]
    years_of_ex:Annotated[float,Field(...,gt=0,lt=50,description="Years of Experience")]

class salary_response(BaseModel):

    predicted_salary: float
    
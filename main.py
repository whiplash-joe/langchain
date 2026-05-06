import os

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

load_dotenv()


def main():
    print("Hello from langchain-course!")
    information = """Eminem, real name Marshall Bruce Mathers III, was born on October 17, 1972, 
in St. Joseph, Missouri. He grew up in Detroit, Michigan in a very poor 
neighborhood and had a difficult childhood. His father abandoned the family 
when he was young and he moved frequently with his mother.

He started rapping at age 14 and faced constant rejection because he was 
a white rapper in a genre dominated by Black artists. He dropped out of 
high school in 9th grade.

Despite all obstacles, he became one of the best-selling music artists 
of all time with over 220 million records sold worldwide. He has won 
15 Grammy Awards and is considered one of the greatest rappers of all time.

He struggled with drug addiction and almost died from a methadone overdose 
in 2007. He got sober and made a comeback with the album Relapse in 2009.

His daughter Hailie Jade was his biggest motivation to keep going during 
his darkest times.
"""
    summry_template = """ given the information {information} about a person I want you to create:
    1. A short summary
    2. two interesting facts about them
    3. The lessons I can learn from his life. """
    summary_prompt_template = PromptTemplate(
        input_variables=["information"], template=summry_template
    )
    llm = ChatGroq(temperature=0, model="llama-3.3-70b-versatile")
    chain = summary_prompt_template | llm
    response = chain.invoke(input={"information": information})
    print(response.content)


if __name__ == "__main__":

    main()

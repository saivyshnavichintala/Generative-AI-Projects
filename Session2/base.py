from abc import ABC ,abstractmethod
class LLmProvider(ABC) :
    @abstractmethod
    def generate_response(self,Promt:str)->str:
        pass
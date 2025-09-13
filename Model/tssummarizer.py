from transformers import AutoTokenizer,AutoModelForSeq2SeqLM,BitsAndBytesConfig
from utils.healper import handle_exception
from utils.logger import logger
import yaml
import torch 

class T5Summarizer:
    def __init__(self,config_path='dvc.yaml'):
        self.config_file=self.load_config(config_path)
        self.model_name=self.config_file.get('model2','t5-base')

        try:
            logger.info("Starting the loading process of model2")
            #self.quantization_config=self.quantization()
            self.tokenizer=AutoTokenizer.from_pretrained(self.model_name,use_auth_token=False)
            self.model2=AutoModelForSeq2SeqLM.from_pretrained(self.model_name,use_auth_token=False)
            logger.info("Model2 successfully loaded")
        except Exception as e:
            logger.error("model2 loading unsuccessfull.....")
            raise

    def load_config(self,path):
        try:
            with open(path,'r') as file:
                return yaml.safe_load(file)
        except Exception as e:
            logger.error(f"error occured : {e}")
            raise
    
    def quantization(self):
        return BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True,bnb_4bit_quant_type='nf4')
    
    @handle_exception
    def summerization(self,input):
        input_tokens=self.tokenizer(input,return_tensors='pt')['input_ids']
        logger.info("Start Generating summary")
        with torch.no_grad():
            output=self.model2.generate(
                input_tokens,
                max_new_tokens=1024,
                early_stopping=True,
                do_sample=True,
                top_k=30,
                temperature=0.7
            )
        outputs=self.tokenizer.batch_decode(output,skip_special_tokens=True,skip_prompt=True)
        logger.info("summarization ended")
        return outputs[0]
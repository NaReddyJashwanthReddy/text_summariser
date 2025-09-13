from transformers import BartTokenizer,BartForConditionalGeneration,BitsAndBytesConfig
import torch
import yaml
from utils.healper import handle_exception
from utils.logger import logger

class BartSummarizer:

    def __init__(self,config_path='dvc.yaml'):
        self.config_file=self.load_config(config_path)
        self.model_name=self.config_file.get('model1','facebook/bart-large-cnn')

        try : 
            logger.info(f'Model name : {self.model_name}')
            #self.quantization_config=self.quantization()
            self.tokenizer=BartTokenizer.from_pretrained(self.model_name,use_auth_token=False)
            self.bartmodel=BartForConditionalGeneration.from_pretrained(self.model_name,use_auth_token=False)
            self.bartmodel.eval()
            logger.info('successfully loaded the model')
        except Exception as e:
            logger.error(f"Error loading model {self.model_name}: {e}", exc_info=True)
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
            output=self.bartmodel.generate(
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
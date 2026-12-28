import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
import argparse

from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM

from src.inference import generate_from_tokens
from src.model_loader import load_model
from src.models import StoryDataset

def perplexityScore(story, gpt2Tokenizer, gpt2Model, device):

    #encode the story with GPT2's tokenizer
    encodedStory = gpt2Tokenizer(story, return_tensors="pt").to(device)

    with torch.no_grad():
        loss = gpt2Model(**encodedStory, labels=encodedStory["input_ids"]).loss

    ppl = torch.exp(loss).item()
    return ppl

#Count how many times the keywords appear in the generated story
def countKeywords(keyword_tokens, story_tokens):
    words = story_tokens.copy()
    included = 0
    for kw in keyword_tokens:
        if kw in words:
            included += 1
            words.remove(kw)
    return included
            
def evaluate(arModel, diffModel, dataloader, device, gpt2Tokenizer, gpt2Model, temp, bias_scale, steps, numSamples):

    tokenizer = arModel.tokenizer
    arTimes = 0
    diffTimes = 0

    arTokens = 0
    diffTokens = 0

    arKWsIncluded = 0
    diffKWsIncluded = 0

    basePPL = 0
    arPPL = 0
    diffPPL = 0

    for story in tqdm(dataloader):

        #extract the keywords and story
        keywordTokens = story[0, :3].tolist()
        storyText = tokenizer.decode(story[0, 4:-1].tolist())

        #Baseline Metrics
        basePPL += perplexityScore(storyText, gpt2Tokenizer, gpt2Model, device)

        #Autoregression Metrics
        result = generate_from_tokens(arModel, keywordTokens, temp, bias_scale)
        arstory = result["story"]
        arTimes += result["generation_time"]
        arTokens += result["token_count"]
        arKWsIncluded += countKeywords(keywordTokens, tokenizer.encode(arstory))
        arPPL += perplexityScore(arstory, gpt2Tokenizer, gpt2Model, device)

        #Diffusion Metrics
        result = generate_from_tokens(diffModel, keywordTokens, temp, bias_scale, steps)
        diffStory = result["story"]
        diffTimes += result["generation_time"]
        diffTokens += result["token_count"]
        diffKWsIncluded += countKeywords(keywordTokens, tokenizer.encode(diffStory))
        diffPPL += perplexityScore(diffStory, gpt2Tokenizer, gpt2Model, device)

    #Autoregression Metrics
    avgARtime = arTimes / numSamples
    arKeywordRate = arKWsIncluded / (numSamples*3)
    avgARlen = arTokens / numSamples
    avgARppl = arPPL / numSamples

    #Diffusion Metrics
    avgDifftime = diffTimes / numSamples
    diffKeywordRate = diffKWsIncluded / (numSamples*3)
    avgDiffLen = diffTokens / numSamples
    avgDiffppl = diffPPL / numSamples

    #Print Metrics
    print("\n")
    print(f"Average Autoregression Response Time: {avgARtime:.2f} seconds")
    print(f"Autoregression Keyword Rate: {(arKeywordRate * 100):.2f}% ({arKWsIncluded} / {numSamples * 3})")
    print(f"Average Autoregression Response Length: {avgARlen} tokens")
    print(f"Average Autoregression Perplexity Score: {avgARppl:.2f}")

    print("\n")
    print(f"Average Diffusion Response Time: {avgDifftime:.2f} seconds")
    print(f"Diffusion Keyword Rate: {(diffKeywordRate * 100):.2f}% ({diffKWsIncluded} / {numSamples * 3})")
    print(f"Average Diffusion Response Length: {avgDiffLen} tokens")
    print(f"Average Diffusion Perplexity Score: {avgDiffppl:.2f}")

    print("\n")
    print(f"Baseline Perplexity: {(basePPL/numSamples):.1f} | Autoregression Perplexity: {avgARppl:.1f} | Diffusion Perplexity: {avgDiffppl:.1f}")
    

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--bias_scaling", type=float, default=0.08)
    parser.add_argument("--diffusion_steps", type=int, default=128)
    args = parser.parse_args()
    
    #set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    #gather data
    num_samples = args.samples

    data_dir = Path(__file__).resolve().parents[1] / "data"
    test_stories = np.load(data_dir / "validation_stories.npy", mmap_mode="r")[:num_samples]
    test_keywords = np.load(data_dir / "validation_keywords.npy", mmap_mode="r")[:num_samples]

    #Create dataset from stories and keywords
    dataset = StoryDataset(test_stories, test_keywords)
    num_samples = len(dataset)

    #Create dataloader
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

    #load models
    ar_model = load_model("ar", device, local=True)
    diff_model = load_model("diffusion", device, local=True)

    #GPT-2 Tokenizer and Model for perplexity scoring
    gpt2Tokenizer = AutoTokenizer.from_pretrained("gpt2")
    gpt2Model = AutoModelForCausalLM.from_pretrained("gpt2").to(device).eval()

    #run evals
    evaluate(ar_model, diff_model, dataloader, device, gpt2Tokenizer, gpt2Model, 
             temp=args.temperature, bias_scale=args.bias_scaling, steps=args.diffusion_steps, numSamples=num_samples)

if __name__ == "__main__":
    main()
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
import time
import argparse

from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM

from src.models import StoryTransformer, StoryDataset, tokenizer
from src.models import PAD_ID, SEP_ID, EOS_ID, MASK_ID, UNK_ID, MAX_LENGTH, PREFIX_LENGTH

def perplexityScore(story, gpt2Tokenizer, gpt2Model, device):

    #encode the story with GPT2's tokenizer
    encodedStory = gpt2Tokenizer(story, return_tensors="pt").to(device)

    with torch.no_grad():
        loss = gpt2Model(**encodedStory, labels=encodedStory["input_ids"]).loss

    ppl = torch.exp(loss).item()
    return ppl

def generateWithAR(model, device, kw_tokens, temp, scale_factor):
    model.eval()

    kw_tokens = kw_tokens.copy()

    #Add in the seperator token
    tokens = kw_tokens.copy()
    tokens.append(SEP_ID)

    with torch.no_grad():
        scaling = 0
        generated = torch.tensor([tokens]).to(device).long()

        #append generated outputs to chain
        for i in range(MAX_LENGTH-4):
            #logits
            outputs = model(generated)

            #scale the logits to increase their odds as the story progresses
            logits = outputs[0, -1, :]
            logits[kw_tokens] += scaling

            #softmax
            probs = torch.softmax((logits / temp), dim=-1)

            #sample token and increase scaling
            next_token = torch.multinomial(probs, num_samples=1)
            scaling += scale_factor

            #Remove the kw token from the boosting list if it gets used
            if(next_token.item() in kw_tokens):
                kw_tokens.remove(next_token)

            #break if model chooses end of sentence
            if next_token.item() == EOS_ID:
                break

            #append
            generated = torch.cat((generated, next_token.view(1, 1)), dim=1)

    generated_tokens = generated[0, 4:].tolist()
    sentence = tokenizer.decode(generated_tokens)
    return sentence, len(generated_tokens)

def generateWithDiff(model, device, kw_tokens, temp, steps, scale_factor):
    model.eval()

    unused_kw = kw_tokens.copy()

    kw_tokens = kw_tokens.copy()
    kw_tokens.append(SEP_ID)

    with torch.no_grad():
        # Start with fully masked story
        generated = torch.full((1, MAX_LENGTH), MASK_ID).to(device).long()
        # Except the prefix
        generated[0, :PREFIX_LENGTH] = torch.tensor(kw_tokens).to(device)

        for step in range(steps):
            # Percent of the story that should be revealed before this step
            t_now = 1 - step / steps
            # Percent of the story that should be revealed after this step
            t_next = 1 - (step + 1) / steps

            outputs = model(generated)[0]

            # Prevent model from predicting special tokens
            outputs[:, [MASK_ID, UNK_ID, SEP_ID]] = float("-inf")

            #logit biasing
            still_masked = generated[0] == MASK_ID

            # Remove keywords that have already been revealed from unused list
            unused_kw = [kw for kw in unused_kw if not (kw in generated[0, PREFIX_LENGTH:])]

            scaling = scale_factor * (1 - t_now) * (MAX_LENGTH - PREFIX_LENGTH)

            for kw in unused_kw:
                scores = outputs[:, kw].masked_fill(~still_masked, float("-inf"))
                best = scores.argmax()
                outputs[best, kw] += scaling

            # Get probabilities for each token
            probs = torch.softmax((outputs / temp), dim=-1)
            # Sample a token for each position
            sampled = torch.multinomial(probs, num_samples=1).squeeze(1)

            reveal_prob = (t_now - t_next) / t_now
            reveal = still_masked & (torch.rand(MAX_LENGTH, device=device) < reveal_prob)

            generated[0, reveal] = sampled[reveal]

    # remove the prefix
    generated_tokens = generated[0, PREFIX_LENGTH:].tolist()
    # remove everything after the EOS token
    if EOS_ID in generated_tokens:
        generated_tokens = generated_tokens[:generated_tokens.index(EOS_ID)]
    # remove any remaining [PAD] tokens
    generated_tokens = [token for token in generated_tokens if token != PAD_ID]
    sentence = tokenizer.decode(generated_tokens)
    return sentence, len(generated_tokens)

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
        start = time.perf_counter()
        arstory, numTokens = generateWithAR(arModel, device, keywordTokens, temp, bias_scale)
        arTimes += time.perf_counter() - start
        arTokens += numTokens
        arKWsIncluded += countKeywords(keywordTokens, tokenizer.encode(arstory))
        arPPL += perplexityScore(arstory, gpt2Tokenizer, gpt2Model, device)

        #Diffusion Metrics
        start = time.perf_counter()
        diffStory, numTokens = generateWithDiff(diffModel, device, keywordTokens, temp, steps, bias_scale)
        diffTimes += time.perf_counter() - start
        diffTokens += numTokens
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
    parser.add_argument("--bias_scale", type=float, default=0.08)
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
    ar_model = StoryTransformer(len(tokenizer), causal=True).to(device)
    ar_model.load_state_dict(torch.load(data_dir / "autoregressive.pt", map_location=device))

    diff_model = StoryTransformer(len(tokenizer), causal=False).to(device)
    diff_model.load_state_dict(torch.load(data_dir / "diffusion.pt", map_location=device))

    #GPT-2 Tokenizer and Model for perplexity scoring
    gpt2Tokenizer = AutoTokenizer.from_pretrained("gpt2")
    gpt2Model = AutoModelForCausalLM.from_pretrained("gpt2").to(device).eval()

    #run evals
    evaluate(ar_model, diff_model, dataloader, device, gpt2Tokenizer, gpt2Model, 
             temp=args.temperature, bias_scale=args.bias_scale, steps=args.diffusion_steps, numSamples=num_samples)

if __name__ == "__main__":
    main()
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
import time

from torch.utils.data import Dataset, DataLoader

from models import StoryTransformer, StoryDataset, tokenizer
from models import PAD_ID, SEP_ID, EOS_ID, MASK_ID, UNK_ID, MAX_LENGTH, PREFIX_LENGTH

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

def generateWithDiff(model, device, kw_tokens, temp, steps):
    model.eval()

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

            # Get probabilities for each token
            probs = torch.softmax((outputs / temp), dim=-1)
            # Sample a token for each position
            sampled = torch.multinomial(probs, num_samples=1).squeeze(1)

            still_masked = generated[0] == MASK_ID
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

def countKeywords(keyword_tokens, story_tokens):
    words = story_tokens.copy()
    included = 0
    for kw in keyword_tokens:
        if kw in words:
            included += 1
            words.remove(kw)
    return included
            
def evaluate(arModel, diffModel, dataloader, device, temp, scale_factor, steps, numSamples):

    arTimes = 0
    diffTimes = 0

    arTokens = 0
    diffTokens = 0

    arKWsIncluded = 0
    diffKWsIncluded = 0

    for story in tqdm(dataloader):

        keyword_tokens = story[0, :3].tolist()

        start = time.perf_counter()
        story, numTokens = generateWithAR(arModel, device, keyword_tokens, temp, scale_factor)
        arTimes += time.perf_counter() - start
        arTokens += numTokens
        arKWsIncluded += countKeywords(keyword_tokens, tokenizer.encode(story))

        start = time.perf_counter()
        story, numTokens = generateWithDiff(diffModel, device, keyword_tokens, temp, steps)
        diffTimes += time.perf_counter() - start
        diffTokens += numTokens
        diffKWsIncluded += countKeywords(keyword_tokens, tokenizer.encode(story))

    avgARtime = arTimes / numSamples
    arKeywordRate = arKWsIncluded / (numSamples*3)
    avgARlen = arTokens / numSamples

    avgDifftime = diffTimes / numSamples
    diffKeywordRate = diffKWsIncluded / (numSamples*3)
    avgDiffLen = diffTokens / numSamples

    print("\n")
    print(f"Average AR Response Time: {avgARtime:.2f} seconds")
    print(f"AR Keyword Rate: {(arKeywordRate * 100):.2f}% ({arKWsIncluded} / {numSamples * 3})")
    print(f"Average AR Response Length: {avgARlen}")

    print("\n")
    print(f"Average Diffusion Response Time: {avgDifftime:.2f} seconds")
    print(f"Diffusion Keyword Rate: {(diffKeywordRate * 100):.2f}% ({diffKWsIncluded} / {numSamples * 3})")
    print(f"Average Diffusion Response Length: {avgDiffLen}")
    

def main():
    #set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    #gather data
    num_samples = 1

    data_dir = Path(__file__).resolve().parent / "data"
    test_stories = np.load(data_dir / "validation_stories.npy", mmap_mode="r")[:num_samples]
    test_keywords = np.load(data_dir / "validation_keywords.npy", mmap_mode="r")[:num_samples]

    #Create dataset from stories and keywords
    dataset = StoryDataset(test_stories, test_keywords)

    #Create dataloader
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

    #load models
    ar_model = StoryTransformer(len(tokenizer), causal=True).to(device)
    ar_model.load_state_dict(torch.load("data/autoregressive.pt"))

    diff_model = StoryTransformer(len(tokenizer), causal=False).to(device)
    diff_model.load_state_dict(torch.load("data/diffusion.pt"))

    #run evals
    evaluate(ar_model, diff_model, dataloader, device, temp=0.7, scale_factor=0, steps=1, numSamples=num_samples)

if __name__ == "__main__":
    main()
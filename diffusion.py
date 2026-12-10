from pathlib import Path
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from models import StoryTransformer, StoryDataset
from models import PAD_ID, UNK_ID, SEP_ID, EOS_ID, MASK_ID, MAX_LENGTH, PREFIX_LENGTH, tokenizer


def generateBatch(batch):
    # Pad the batch to the maximum length
    padded = torch.full((len(batch), MAX_LENGTH), PAD_ID)
    for i, story in enumerate(batch):
        padded[i, : story.size(0)] = story
    return padded

# Forward process: start with a story and mask it over a number of steps
def maskStory(batch, t):
    # Make each token in the story masked with probability t
    masked = torch.rand(batch.shape, device=batch.device) < t.unsqueeze(1)

    # Except the keywords or separator
    masked[:, :PREFIX_LENGTH] = False

    noisy = batch.masked_fill(masked, MASK_ID)
    return noisy, masked

def train(model, dataloader, epochs, device):
    criterion = nn.CrossEntropyLoss(reduction="none")
    optimizer = optim.Adam(model.parameters(), lr=0.0001)

    model.train()

    for epoch in tqdm(range(epochs)):
        epochLoss = 0
        for batch in tqdm(dataloader):
            batch = batch.to(device)

            # Use a random t for each story
            t = 0.001 + torch.rand(batch.size(0), device=device) * 0.998

            # mask the stories
            inputs, masked = maskStory(batch, t)

            # model outputs
            outputs = model(inputs)

            # loss of every token
            tokenLoss = criterion(
                outputs.reshape(-1, model.vocabSize),
                batch.reshape(-1),
            ).reshape(batch.shape)

            # Weight the losses by the masking probabilities
            weights = masked / t.unsqueeze(1)
            # Normalize the loss by the number of tokens in the batch (excluding keywords and separator)
            loss = (tokenLoss * weights).sum() / (batch.size(0) * (MAX_LENGTH - PREFIX_LENGTH))

            #backprop
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epochLoss += loss.item()

        print(f"Epoch [{epoch + 1}/{epochs}] | Loss: {(epochLoss / len(dataloader)):.4f}")

    return model

# Reverse process: start with a fully masked story and unmask it over a number of steps
def generate(model, device, keywords, temp, scale_factor, steps):
    model.eval()

    kw_tokens = []
    for word in keywords:
        kw_tokens.append(tokenizer.encode(word)[0])

    unused_kw = kw_tokens.copy()

    tokens = kw_tokens.copy()
    tokens.append(SEP_ID)

    with torch.no_grad():
        # Start with fully masked story
        generated = torch.full((1, MAX_LENGTH), MASK_ID).to(device).long()
        # Except the prefix
        generated[0, :PREFIX_LENGTH] = torch.tensor(tokens).to(device)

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
    return sentence

def main():
    #set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    #gather data
    data_dir = Path(__file__).resolve().parent / "data"
    train_stories = np.load(data_dir / "train_stories.npy", mmap_mode="r")
    train_keywords = np.load(data_dir / "train_keywords.npy", mmap_mode="r")

    #Create dataset from stories and keywords
    dataset = StoryDataset(train_stories, train_keywords)

    #Create dataloader
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True, collate_fn=generateBatch)

    model = StoryTransformer(vocabSize=len(tokenizer), causal=False).to(device)

    #train model
    model = train(model, dataloader, epochs=3, device=device)
    torch.save(model.state_dict(), data_dir / "diffusion.pt")

    #test model
    model.load_state_dict(torch.load(data_dir / "diffusion.pt", map_location=device))
    story = generate(model, device, ["park", "monkey", "apple"], temp=0.7, scale_factor=0.08, steps=128)
    print("\n" + story + "\n")


if __name__ == "__main__":
    main()

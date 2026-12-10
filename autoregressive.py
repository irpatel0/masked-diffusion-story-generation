from pathlib import Path
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from models import StoryTransformer, StoryDataset
from models import PAD_ID, SEP_ID, EOS_ID, MAX_LENGTH, tokenizer


def generateBatch(batch):
    #Get the longest story in the batch
    max_len = max(story.size(0) for story in batch)
    #Pad each story up the the longest length in the batch
    padded = torch.full((len(batch), max_len), PAD_ID)
    for i, story in enumerate(batch):
        padded[i, : story.size(0)] = story
    return padded


def train(model, dataloader, epochs, device):
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)
    optimizer = optim.Adam(model.parameters(), lr=0.0001)

    model.train()

    for epoch in tqdm(range(epochs)):
        epochLoss = 0
        for batch in tqdm(dataloader):
            batch = batch.to(device)

            #keywords, seperator, and everything up until the last word
            inputs = batch[:, :-1]

            #model outputs
            outputs = model(inputs)

            #loss
            loss = criterion(
                outputs[:, 3:, :].reshape(-1, model.vocabSize), #Remove the predictions coming from keywords
                batch[:, 4:].reshape(-1), #Remove the keywords and seperator
            )

            #backprop
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epochLoss += loss.item()

        print(f"Epoch [{epoch + 1}/{epochs}] | Loss: {(epochLoss / len(dataloader)):.4f}")

    torch.save(model.state_dict(), "data/autoregressive.pt")

    return model

def eval(model, dataloader, device):
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)

    model.eval()
    evalLoss = 0
    for batch in tqdm(dataloader):
        batch = batch.to(device)
        #keywords, seperator, and everything up until the last word
        inputs = batch[:, :-1]
        #model outputs
        outputs = model(inputs)
        #loss
        loss = criterion(
            outputs[:, 3:, :].reshape(-1, model.vocabSize), #Remove the predictions coming from keywords
            batch[:, 4:].reshape(-1), #Remove the keywords and seperator
        )
        evalLoss += loss.item()
    print(f"Loss: {(evalLoss / len(dataloader)):.4f}")

def generate(model, device, keywords, temp, scale_factor):
    model.eval()

    #Take in the raw words and turn them into tokens
    kw_tokens = []
    for word in keywords:
        kw_tokens.append(tokenizer.encode(word)[0])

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
    return sentence

def main():
    #set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    #gather data
    data_dir = Path(__file__).resolve().parent / "data"
    train_stories = np.load(data_dir / "train_stories.npy", mmap_mode="r")
    train_keywords = np.load(data_dir / "train_keywords.npy", mmap_mode="r")
    test_stories = np.load(data_dir / "validation_stories.npy", mmap_mode="r")
    test_keywords = np.load(data_dir / "validation_keywords.npy", mmap_mode="r")

    #Create dataset from stories and keywords
    train_dataset = StoryDataset(train_stories, train_keywords)
    test_dataset = StoryDataset(test_stories, test_keywords)

    #Create dataloaders
    train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True, collate_fn=generateBatch)
    test_dataloader = DataLoader(test_dataset, batch_size=32, shuffle=True, collate_fn=generateBatch)

    model = StoryTransformer(vocabSize=len(tokenizer), causal=True).to(device)

    # train model
    model = train(model, train_dataloader, epochs=3, device=device)

    # eval model & num params
    model.load_state_dict(torch.load("data/autoregressive.pt"))
    eval(model, test_dataloader, device=device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params}")

    #use model
    model.load_state_dict(torch.load("data/autoregressive.pt"))
    story = generate(model, device, keywords=["park", "monkey", "apple"], temp=0.7, scale_factor=0.08)
    print("\n" + story + "\n")


if __name__ == "__main__":
    main()
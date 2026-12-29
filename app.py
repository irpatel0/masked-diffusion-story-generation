from html import escape
from pathlib import Path

import spaces
import gradio as gr

from src.inference import countKeywords, encode_keywords, generate_from_tokens
from src.model_loader import load_model


ar_model = load_model("ar")
diff_model = load_model("diffusion")
tokenizer = ar_model.tokenizer
examples = [
    ["rocket", "moon", "friendly"],
    ["park", "monkey", "apple"],
    ["dog", "ball", "happy"],
]


@spaces.GPU
def generate_both(tokens, temp, bias_scaling, steps):
    ar = generate_from_tokens(ar_model, tokens, temp, bias_scaling)
    diff = generate_from_tokens(diff_model, tokens, temp, bias_scaling, steps)
    return ar, diff


def story_panel(title, description, pattern, result=None, keywords=None):
    if result is None:
        # The two patterns illustrate which positions have been revealed.
        cells = "".join(f'<i class="cell-{bit}"></i>' for bit in pattern)
        body = f'<div class="preview"><div aria-hidden="true">{cells}</div>{description}</div>'
        elapsed = length = usage = "&mdash;"
    else:
        story = result["story"]
        words = tokenizer.encode(story)
        hits = countKeywords(keywords, words)
        usage = f"{hits}/3 ({hits / 3:.0%})"
        elapsed = f'{result["generation_time"]:.2f} s'
        length = result["token_count"]

        # Match whole tokens using the training tokenizer, preserving spaces and punctuation.
        ids = iter(words)

        def highlight(match):
            text = escape(match.group())
            return f"<mark>{text}</mark>" if next(ids) in keywords else text

        body = tokenizer.WORD_OR_SYMBOL.sub(highlight, story)

    return f"""
    <section class="story">
        <h2>{title}</h2>
        <div class="prose-text" tabindex="0">{body}</div>
        <dl>
            <div><dt>Generation time</dt><dd>{elapsed}</dd></div>
            <div><dt>Tokens</dt><dd>{length}</dd></div>
            <div><dt>Keywords used</dt><dd>{usage}</dd></div>
        </dl>
    </section>"""


ar_panel = ("Autoregressive", "Builds the story one word at a time, from left to right.", "1111100000")
diff_panel = ("Masked diffusion", "Reveals words throughout the story over several steps.", "0101100101")


def generate(kw1, kw2, kw3, temp, bias_scaling, steps):
    try:
        tokens = encode_keywords(tokenizer, [kw1, kw2, kw3])
        ar, diff = generate_both(tokens, temp, bias_scaling, steps)
    except ValueError as e:
        raise gr.Error(str(e)) from e

    return story_panel(*ar_panel, ar, tokens), story_panel(*diff_panel, diff, tokens)


with gr.Blocks(title="Story Generation", fill_width=True) as demo:
    gr.HTML("""
    <header id="intro">
        <h1>Story Generation</h1>
        <nav aria-label="Project resources">
            <a href="https://github.com/irpatel0/masked-diffusion-story-generation" target="_blank" rel="noopener">GitHub ↗</a>
            <a href="https://huggingface.co/irpatel0/masked-diffusion-story-generation" target="_blank" rel="noopener">Models ↗</a>
            <a href="https://github.com/irpatel0/masked-diffusion-story-generation/blob/master/docs/Diffusion%20Language%20Models%20for%20Story%20Generation.pdf" target="_blank" rel="noopener">Report ↗</a>
        </nav>
        <p>Give both models the same three words and compare their stories.</p>
    </header>
    """, apply_default_css=False)

    with gr.Row():
        with gr.Column(elem_classes="ar-panel"):
            ar_story = gr.HTML(story_panel(*ar_panel), apply_default_css=False)
        with gr.Column(elem_classes="diff-panel"):
            diff_story = gr.HTML(story_panel(*diff_panel), apply_default_css=False)

    with gr.Row():
        keywords = [
            gr.Textbox(label=f"Keyword {i}", value=word, min_width=80)
            for i, word in enumerate(examples[0], 1)
        ]

    with gr.Row(elem_id="prompts"):
        gr.Markdown("Try an example", elem_id="examples-label")
        for prompt in examples:
            preset = gr.Button(" · ".join(prompt), size="sm", min_width=145, scale=0)
            preset.click(lambda words=prompt: words, inputs=[], outputs=keywords, queue=False)

    generate_btn = gr.Button("Generate stories", variant="primary", elem_id="generate")

    with gr.Accordion("Advanced Settings", open=False):
        temp = gr.Slider(0.1, 1.5, value=0.7, step=0.05, label="Temperature",
                         info="Lower values use more predictable words. Higher values add variety.")
        bias = gr.Slider(0.0, 0.5, value=0.08, step=0.01, label="Keyword Bias",
                         info="Boosts requested words until they appear. Set to zero to disable the boost.")
        steps = gr.Slider(1, 256, value=128, step=1, precision=0, label="Diffusion Steps",
                          info="More steps improve the quality of the diffusion generated story, but take longer.")
        gr.Examples(examples=[[8], [16], [32], [64], [128], [256]], inputs=[steps], label="Quick Presets")

    generate_btn.click(
        fn=generate,
        inputs=[*keywords, temp, bias, steps],
        outputs=[ar_story, diff_story],
    )

if __name__ == "__main__":
    theme = gr.themes.Base(primary_hue="blue", neutral_hue="slate", font=["Arial", "sans-serif"])
    demo.launch(theme=theme, css=Path(__file__).with_suffix(".css").read_text(encoding="utf-8"))

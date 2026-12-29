from html import escape
from pathlib import Path
from random import sample

import spaces
import gradio as gr

from src.inference import countKeywords, encode_keywords, generate_from_tokens
from src.model_loader import load_model


ar_model = load_model("ar")
diff_model = load_model("diffusion")
tokenizer = ar_model.tokenizer
prompt_words = [tokenizer.decode([i]) for i in range(len(tokenizer))]
prompt_words = [word for word in prompt_words if word.isalpha()]
examples = [
    ["rocket", "moon", "friendly"],
    ["park", "monkey", "apple"],
    ["dog", "ball", "happy"],
]
example_words = [word for prompt in examples for word in prompt]
keyword_choices = list(dict.fromkeys(example_words + prompt_words))


@spaces.GPU(duration=5)
def generate_both(tokens, temp, bias_scaling, steps, live):
    ar = generate_from_tokens(ar_model, tokens, temp, bias_scaling)
    reveal_steps = [] if live else None
    diff = generate_from_tokens(diff_model, tokens, temp, bias_scaling, steps, reveal_steps=reveal_steps)
    return ar, diff, reveal_steps

def sample_random_words():
    return sample(prompt_words, 3)

def story_panel(title, description, pattern, result=None, keywords=None, duration=0, reveal_steps=None, steps=None):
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

        if duration:
            if reveal_steps is None:
                steps = len(words)
                reveal_steps = range(1, steps + 1)
            if len(reveal_steps) != len(words):
                duration = 0
        ids = enumerate(words)

        def highlight(match):
            index, token = next(ids)
            text = escape(match.group())
            tag = "mark" if token in keywords else "span"
            if not duration:
                return f"<mark>{text}</mark>" if tag == "mark" else text
            progress = reveal_steps[index] / steps
            return f'<{tag} class="reveal" style="--when:{progress:.6f}">{text}</{tag}>'

        body = tokenizer.WORD_OR_SYMBOL.sub(highlight, story)

    return f"""
    <section class="story{' playback' if duration else ''}" style="--duration:{duration:.6f}s">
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
empty_stories = (story_panel(*ar_panel), story_panel(*diff_panel))


def generation_controls(busy):
    return (
        gr.update(value="Generating…" if busy else "Generate stories", interactive=not busy),
        *(gr.update(interactive=not busy) for _ in (*keywords, *presets)),
    )


def generate(kw1, kw2, kw3, temp, bias_scaling, steps, live=True):
    try:
        keywords = encode_keywords(tokenizer, [kw1, kw2, kw3])
        ar, diff, reveal_steps = generate_both(keywords, temp, bias_scaling, steps, live)
    except ValueError as e:
        raise gr.Error(str(e)) from e

    # Fit the slower model into six seconds while preserving the measured time ratio.
    longest = max(ar["generation_time"], diff["generation_time"])
    scale = 6 / longest if live and longest else 0
    return (
        story_panel(*ar_panel, ar, keywords, ar["generation_time"] * scale),
        story_panel(*diff_panel, diff, keywords, diff["generation_time"] * scale, reveal_steps, steps),
    )


with gr.Blocks(title="Story Generation", fill_width=True) as demo:
    gr.HTML("""
    <header id="intro">
        <h1>Story Generation</h1>
        <nav aria-label="Project resources">
            <a href="https://github.com/irpatel0/masked-diffusion-story-generation" target="_blank" rel="noopener">GitHub ↗</a>
            <a href="https://huggingface.co/irpatel0/masked-diffusion-story-generation" target="_blank" rel="noopener">Models ↗</a>
            <a href="https://github.com/irpatel0/masked-diffusion-story-generation/blob/master/docs/Diffusion%20Language%20Models%20for%20Story%20Generation.pdf" target="_blank" rel="noopener">Report ↗</a>
        </nav>
        <p>Type to search, then select three words to compare both models' stories.</p>
    </header>
    """, apply_default_css=False)

    with gr.Row():
        with gr.Column(elem_classes="ar-panel"):
            ar_story = gr.HTML(empty_stories[0], apply_default_css=False)
        with gr.Column(elem_classes="diff-panel"):
            diff_story = gr.HTML(empty_stories[1], apply_default_css=False)
    stories = [ar_story, diff_story]

    with gr.Row(elem_id="keywords"):
        keywords = [
            gr.Dropdown(
                choices=keyword_choices, value=word, label=f"Keyword {i}",
                filterable=True, allow_custom_value=False, num_choices_shown=5,
                min_width=180,
            )
            for i, word in enumerate(examples[0], 1)
        ]

    gr.on([word.change for word in keywords], lambda: empty_stories, outputs=stories,
          queue=False, show_progress="hidden")

    presets = []
    with gr.Row(elem_id="prompts"):
        gr.Markdown("Try an example", elem_id="examples-label")
        for prompt in examples:
            preset = gr.Button(" · ".join(prompt), size="sm", min_width=145, scale=0)
            presets.append(preset)
            preset.click(lambda words=prompt: (*words, *empty_stories), inputs=[],
                         outputs=[*keywords, *stories], queue=False, show_progress="hidden")
        shuffle = gr.Button("Random", elem_id="random-prompt", size="sm", min_width=0, scale=0)
        presets.append(shuffle)
        shuffle.click(fn=sample_random_words, inputs=[], outputs=keywords,
                      queue=False, show_progress="hidden")

    generate_btn = gr.Button("Generate stories", variant="primary", elem_id="generate")

    with gr.Accordion("Advanced Settings", open=False):
        live = gr.Checkbox(
            label="Animate generation", value=True,
            info="Animate the generation steps of each model.",
        )
        temp = gr.Slider(0.1, 1.5, value=0.7, step=0.05, label="Temperature",
                         info="Lower values use more predictable words. Higher values add variety.")
        bias = gr.Slider(0.0, 0.5, value=0.08, step=0.01, label="Keyword Bias",
                         info="Boosts requested words until they appear. Set to zero to disable the boost.")
        steps = gr.Slider(1, 256, value=128, step=1, precision=0, label="Diffusion Steps",
                          info="More steps improve the quality of the diffusion generated story, but take longer.")
        gr.Examples(examples=[[8], [16], [32], [64], [128], [256]], inputs=[steps], label="Quick Presets")

    controls = [generate_btn, *keywords, *presets]
    run = generate_btn.click(
        fn=lambda: (*generation_controls(True), *empty_stories),
        outputs=[*controls, *stories], queue=False, show_progress="hidden",
    ).then(
        fn=generate,
        inputs=[*keywords, temp, bias, steps, live],
        outputs=stories,
        show_progress="hidden",
    )
    for finish in (run.success, run.failure):
        finish(lambda: generation_controls(False), outputs=controls, queue=False, show_progress="hidden")

    #scroll to the ar story if the generation is successful.
    run.success(fn=None, js="""() => {
        if (!matchMedia("(max-width: 680px)").matches) return;
        const first = document.querySelector(".ar-panel .story");
        if (first && first.getBoundingClientRect().top < 0) {
            const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
            first.scrollIntoView({block: "start", behavior: reduced ? "instant" : "smooth"});
        }
    }""")

if __name__ == "__main__":
    theme = gr.themes.Base(primary_hue="blue", neutral_hue="slate", font=["Arial", "sans-serif"])
    demo.launch(theme=theme, css=Path(__file__).with_suffix(".css").read_text(encoding="utf-8"))

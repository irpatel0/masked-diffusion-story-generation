import spaces
import gradio as gr
from src.inference import generate_story
from src.model_loader import load_model



ar_model = load_model("ar")
diff_model = load_model("diffusion")

@spaces.GPU
def generate(kw1, kw2, kw3, temp, bias_scaling, steps):

    keywords = [kw1, kw2, kw3]

    try:
        ar_result = generate_story(ar_model, keywords, temp, bias_scaling)
        diff_result = generate_story(diff_model, keywords, temp, bias_scaling, steps)
    except ValueError as e:
        raise gr.Error(str(e)) from e

    result = (
        ar_result["story"],
        diff_result["story"],
        f'**Generation Time:** {ar_result["generation_time"]:.2f}s' + " · " +
        f'**Tokens:** {ar_result["token_count"]}',
        f'**Generation Time:** {diff_result["generation_time"]:.2f}s' + " · " +
        f'**Tokens:** {diff_result["token_count"]}'
    )

    return result

with gr.Blocks() as demo:
    gr.Markdown("# Story Generation")
    gr.Markdown(
        "Compare autoregressive and masked diffusion language "
        "models by generating stories from three keywords."
    )

    with gr.Row():
        with gr.Column():
            ar_story = gr.Textbox(label="Autoregression", lines=10, interactive=False)
            with gr.Row():
                ar_metrics = gr.Markdown()

        with gr.Column():
            diff_story = gr.Textbox(label="Masked Diffusion", lines=10, interactive=False)
            with gr.Row():
                diff_metrics = gr.Markdown()

    with gr.Row():
        keyword1 = gr.Textbox(label="Keyword 1")
        keyword2 = gr.Textbox(label="Keyword 2")
        keyword3 = gr.Textbox(label="Keyword 3")

    generate_btn = gr.Button("Generate")

    with gr.Accordion("Advanced Settings", open=False):
        temp = gr.Slider(0.1, 1.5, value=0.7, label="Temperature")
        bias = gr.Slider(0.0, 0.5, value=0.08, label="Keyword Bias")

        steps = gr.Slider(1, 256, value=128, step=1, precision=0, label="Diffusion Steps")
        gr.Examples(
            examples=[[8], [16], [32], [64], [128], [256]],
            inputs=[steps],
            label="Quick Presets",
        )

    generate_btn.click(
        fn=generate,
        inputs=[keyword1, keyword2, keyword3, temp, bias, steps],
        outputs=[ar_story, diff_story, ar_metrics, diff_metrics]
    )

if __name__ == "__main__":
    demo.launch()
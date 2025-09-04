!pip install transformers gradio torch

from transformers import pipeline
import gradio as gr

generator = pipeline("text-generation", model="gpt2")

def poetic_rephrase(text):
    prompt = f"Turn the following sentence into a vivid, short poem:\n\n'{text}'\n\nPoetic version:"
    output = generator(prompt, max_new_tokens=40, num_return_sequences=3, do_sample=True, temperature=0.8)
    return output[0]["generated_text"].split("Poetic version:")[-1].strip()

# Gradio UI
demo = gr.Interface(
    fn=poetic_rephrase,
    inputs=gr.Textbox(lines=2, placeholder="Enter a sentence..."),
    outputs=gr.Textbox(label="Poetic Rephrase"),
    title="✨ Poetic Rephraser",
    description="Type in a sentence and watch it transform into a short poem."
)

demo.launch()

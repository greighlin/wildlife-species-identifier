# Step 9: the demo page.
#
# Upload a photo of a wild mammal. The page shows the five most likely
# species with a percent for each. If the model's best guess is below the
# cut-off from step 8, it says it is not sure.
#
# Run:  python source\9_demo.py   (opens a page in the browser)

import gradio as gr
import torch

from common import DEVICE, FINAL_MODEL, MODELS, build_model, plain, read_species

species = read_species()
names = [f"{s['common_name']} ({s['latin_name']})" for s in species]
cutoff = float((MODELS / "cutoff.txt").read_text())
model = build_model(len(species), f"{FINAL_MODEL}.pt")
model.eval()


def identify(photo):
    if photo is None:
        return "Upload a photo first.", None

    # Same preparation as the test photos, then a batch of one.
    image = plain(photo.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        chances = model(image).softmax(1)[0]

    top = chances.topk(5)
    guesses = {names[i]: chance.item() for chance, i in zip(top.values, top.indices)}
    best_name, best_chance = next(iter(guesses.items()))

    if best_chance < cutoff:
        answer = f"Not sure. My best guess is {best_name}, but I am only {best_chance:.0%} confident."
    else:
        answer = f"{best_name}, {best_chance:.0%} confident."
    return answer, guesses


page = gr.Interface(
    fn=identify,
    inputs=gr.Image(type="pil", label="Photo of a wild mammal"),
    outputs=[gr.Textbox(label="Answer"), gr.Label(num_top_classes=5, label="Five best guesses")],
    title="Wildlife Species Identifier",
    description=f"Knows {len(species)} mammal species from iNaturalist photos. "
                "It is weaker on photos from parts of the world with few iNaturalist users, "
                "and it cannot name an animal that is not one of its species.",
    flagging_mode="never",
)

if __name__ == "__main__":
    page.launch(inbrowser=True)

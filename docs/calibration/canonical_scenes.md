# Canonical Showcase & Benchmark Scenes

Every benchmark, quantization A/B test, parity check, and README showcase in `tela` **must reuse these locked canonical assets, prompts, and seeds** instead of inventing one-off scenes.

All inputs are permanently hosted on HuggingFace at [`sfumato-ai/tela-showcase`](https://huggingface.co/datasets/sfumato-ai/tela-showcase).

## Asset Registry

| Asset | HuggingFace URL | RTX 4090 (`workstation-4090-remote`) | RTX 3090 (`workstation`) |
| --- | --- | --- | --- |
| **La Dama Sheet** (`2x`) | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/stills/dama_sheet_dressed_2x.png` | `~/h3-engine-data/showcase/sheets/dama_sheet_dressed_2x.png` | `/media/zuppif/Cancro/tela-assets/canonical/dama_sheet_dressed_2x.png` |
| **La Dama Milan Café** (`4 MP` still) | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/stills/dama_4mp_milan_cafe.png` | `~/h3-engine-data/showcase/4090/dama_4mp_milan_cafe.png` | — |
| **Guide `2 · crush`** (`3.0 s · 73 f`) | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/videos/guide-crush-3s.mp4` | `/home/lurenss/h3-engine-data/r5-opsd05-viz/guide-crush-3s.mp4` | `/media/zuppif/Cancro/tela-assets/canonical/guide-crush-3s.mp4` |
| **Guide `3 · Night Car`** (`3.0 s · 73 f`) | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/videos/drive-car-night-3s.mp4` | `/home/lurenss/h3-engine-data/r5-night-car/drive-car-night-3s.mp4` | `/media/zuppif/Cancro/tela-assets/canonical/drive-car-night-3s.mp4` |
| **La Dama Brooklyn Bridge** (`90 f` Viggle guide) | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/viggle/dama_bridge_source_90f.mp4` | — | `/media/zuppif/Cancro/tela-models/...` |
| **La Dama Café Base** (`1.0 MP · 56 f` Inpaint canvas) | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/refmod/dama_cafe_1mp_base.mp4` | — | — |

---

## Scene 1: `2 · crush` — La Dama Close Selfie Lip-Sync (Ref2VA)

- **Refs:** `dama_sheet_dressed_2x.png:0.92mp`, `guide-crush-3s.mp4`
- **Size / Frames / Audio / Seed:** `--size 0.92mp --frames 73 --audio forced --seed 1489`
- **Standard Pika LoRA & Knots:** `--lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0 --spark on --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0`

```text
subject_definitions:
<Subject 1> is the young Renaissance Italian noblewoman of the character sheet <Picture 1>: her face, pale porcelain skin, hazel-brown eyes, sleek dark chestnut hair parted sharply in the center and tucked behind her ears, thin black horizontal headband across her forehead, long strand of glossy black beads around her neck, deep crimson velvet square-necked bodice with dark brown embroidered trim, fitted slate-blue silk and crimson-gold brocade Renaissance sleeves, and dark charcoal pleated wool skirt.
<Subject 2> is the performer in <Video 1>: her body motion, head turns, expression timing, mouth movement, lip-sync, gaze, position and scale in the frame.
<Subject 3> is the scene of <Video 1>: a bright room with a plain white wall, a close selfie.
<Video 1> is the source video for the target video edit. The performer's face and hair in it are hidden under a heavy blur with landmark dots. The blur and dots only carry her head motion and expression; they are not part of any picture, and they never appear in the target video.

summary:
[video editing + audio reuse] The target video is an edited version of <Video 1>. <Subject 1> from <Picture 1> replaces the performer in <Video 1>, wearing her exact crimson velvet square-necked bodice, slate-blue silk Renaissance sleeves, long black beaded necklace, and thin black forehead headband from <Picture 1>, performing every movement and expression of <Subject 2> in <Subject 3>, with the original sound. The blur and landmark dots on <Video 1> never appear in the target video.

retention_analysis:
<Video 1> (shot length and original sound): partially_preserved - the shot length and the original sound remain; the original performer, her clothes, the blur, and dots are not kept.
<Subject 2> (throughout [Shot 1]): motion_preserved - her head movement, expression timing, mouth movement, lip-sync, gaze, position and scale remain.
<Subject 3> (throughout [Shot 1]): fully_preserved - the same bright room, plain white wall, soft daylight and camera path as <Video 1>.
<Subject 1> (throughout [Shot 1]): fully_preserved - her exact face, sleek dark center-parted hair, thin black forehead headband, black beaded necklace, crimson velvet bodice, and slate-blue silk sleeves come cleanly from <Picture 1>.

detailed_description:
Realistic phone footage in a bright room in soft daylight, filmed as a selfie at arm's length; her hands stay out of view. [Shot 1] <Subject 1> from <Picture 1> replaces the performer in <Video 1> and performs every motion and expression of <Subject 2>, frame by frame, in <Subject 3>: a bright room with a plain white wall behind her. She is framed close from straight ahead, from the top of her head to her chest; the view shows her face, her neck, her shoulders and upper bodice. She wears her exact deep crimson velvet square-necked Renaissance bodice with dark brown trim, slate-blue silk upper sleeves, long glossy black beaded necklace around her neck, and thin black horizontal headband across her forehead from <Picture 1>. Her sleek dark chestnut brown hair is parted sharply in the center and tucked neatly behind her ears. She keeps her front to the camera and never turns. (at 0.0 s) Her lips are pushed into a pout, her eyes on the lens. (at 0.5 s) She holds the pout. (at 1.0 s) She holds the pout, her brows lowering. (at 1.5 s) <Subject 1> (S1) sings along, <d>[English] you've</d>, the pout ending in a frown. (at 2.0 s) (S1) sings along, <d>[English] got a crush</d>, her mouth open. (at 2.5 s) Her mouth stays open, her eyes half closing. She lip-syncs the vocals in the original sound of <Video 1>, whether she speaks or sings; the soundtrack itself is unchanged. The camera starts very close to her face, pulls back by 0.5 s, then stays close with a small handheld drift and roll, matching the framing and speed of <Video 1> throughout. Her face is sharp, natural and fully visible in every frame, lit by the same soft daylight as the room, with real skin texture. The picture is clean, with no blur or dots anywhere. One continuous shot with no cuts.

overall_soundscape:
The original sound of <Video 1>: a pop song with a woman's singing voice.

non_diegetic_music:
N/A
```

---

## Scene 2: `3 · Night Car` — La Dama Back Seat at Night (Ref2VA)

- **Refs:** `dama_sheet_dressed_2x.png:0.92mp`, `drive-car-night-3s.mp4`
- **Size / Frames / Audio / Seed:** `--size 0.92mp --frames 73 --audio forced --seed 1490`
- **Standard Pika LoRA & Knots:** `--lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0 --spark on --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0`

```text
subject_definitions:
<Subject 1> is the young woman of the character sheet <Picture 1>: only her face, identity, hair, and thin black forehead headband. She is a young Renaissance Italian noblewoman with fair porcelain skin, hazel-brown eyes, sleek dark chestnut brown hair parted sharply in the center and tucked behind her ears, wearing a thin black horizontal headband straight across her forehead.
<Subject 2> is the woman in <Video 1>: her body, her clothes and jewellery, her body motion, head turns, hand gestures, expression timing, mouth movement, gaze, position and scale in the frame.
<Subject 3> is the scene of <Video 1>: the back seat of a moving car at night with the window open, close handheld framing.
<Video 1> is the source video for the target video edit. The woman's face and hair in it are hidden under a heavy blur with landmark dots. The blur only carries her head motion and expression; it is not part of any picture, and it never appears in the target video.

summary:
[video editing + audio reuse] The target video is an edited version of <Video 1>. <Subject 2> gets the face and hair and thin black forehead headband of <Subject 1> and keeps everything else, in <Subject 3>, with the original sound. She stays dressed exactly as in <Video 1> in every frame; the blur on <Video 1> is not part of the target video.

retention_analysis:
<Video 1> (shot length and original sound): partially_preserved - the shot length and the sound remain; the woman's face and hair and the blur are not kept.
<Subject 2> (throughout [Shot 1]): partially_preserved - her body, clothes, movement, gestures, expression timing, mouth movement, gaze, position and scale remain; only her face and hair are replaced by those of <Subject 1>.
<Subject 3> (throughout [Shot 1]): fully_preserved - the same car interior, night light, city skyline, overpass and camera path as <Video 1>.
<Subject 1> (throughout [Shot 1]): attribute_transfer - her exact face and hair come from <Picture 1>, not from <Video 1>; her face's skin tone blends naturally with the dim night car lighting and the neck and arms of <Subject 2>, never the colour of the blur.

detailed_description:
Realistic phone footage in the back seat of a moving car at night, filmed by another person holding the phone; she holds nothing. [Shot 1] <Subject 2>, with the face and hair and thin black forehead headband of <Subject 1>, performs her own motion and expressions as shown in <Video 1>, frame by frame, in <Subject 3>: the back seat of a car with the open side window behind her, a lit city skyline across dark water outside, then a concrete overpass with street lamps, and the grey roof lining above. She is framed close from the seat beside her, from the top of her head to her waist, so her head, shoulders, arms and chest show. She wears a black top with thin shoulder straps and a low neckline. Her hair is sleek dark chestnut brown parted in the center and tucked behind her ears, with a thin black horizontal headband across her forehead. She keeps her chest toward the camera the whole time and never turns her body; only her head turns. At the start her head is turned toward the picture left while the night breeze moves her hair, then she faces the lens. She turns her head toward the window at the picture right. She lifts one hand and touches her hair near the top of her head, her eyes half closed. Still lifting her hand, she turns her face up toward the picture right. She lowers her hand and tips her head back with her chin up and her eyes closed. Her head rolls toward the window at the picture right, her face turned up. She keeps her head back for a few seconds, swaying gently with the music. As the car passes under the overpass she turns her face up toward the picture left in profile, lit from the side by the passing lamps. She lowers her head and looks ahead past the camera. At the end she turns her face to the lens and looks straight into the camera, her lips closed. She lip-syncs the vocals in the original sound of <Video 1>, whether she speaks or sings; the soundtrack itself is unchanged. The camera is handheld close to her with a small drift and moves with the car, matching the framing and speed of <Video 1> throughout. Her face is sharp, natural and fully visible in every frame, lit by the same dim city light and passing street lamps as the car at night, with real skin texture. The picture is clean, with no blur or dots anywhere. One continuous shot with no cuts.

overall_soundscape:
The original sound of <Video 1>: music with a steady beat.

non_diegetic_music:
N/A
```

---

## Scene 3: La Dama Milan Café (I2V)

- **Ref:** `dama_4mp_milan_cafe.png:736x1024`
- **Size / Frames / Audio / Seed:** `--width 736 --height 1024 --frames 73 --audio generate --seed 1494`

```text
subject_definitions:
<Subject 1>: The exact young Renaissance Italian noblewoman seated at the sunlit Milanese Carrara marble café table from <Picture 1>, wearing her deep crimson velvet bodice with slate-blue silk sleeves, black beaded necklace, and thin black forehead headband, holding a white porcelain espresso cup with a small white ermine perched beside her on the marble tabletop.

summary:
[image-to-video + audio generation] Living 3-second handheld smartphone video continuing seamlessly from <Picture 1> at the sunlit Milanese sidewalk café during golden hour, with natural ambient café audio.

retention_analysis:
<Picture 1> (scene, subject identity, Renaissance dress, espresso cup, white ermine, Milanese arcade): fully_preserved across all frames.

detailed_description:
[Shot 1] Natural handheld 24mm smartphone video continuing seamlessly from <Picture 1> at the sunlit Milanese Carrara marble sidewalk café table during golden hour. <Subject 1> slowly lifts her small white porcelain espresso cup toward her lips, takes a gentle delicate sip, then lowers the cup slightly toward its saucer with a calm serene half-smile toward the lens while blinking naturally. Beside her on the marble tabletop, the alert small white ermine turns its head curiously toward the espresso cup, twitches its tiny ears and whiskers, and shifts its front paws softly. Warm late-afternoon golden sunlight shimmers gently across the marble table, the velvet fabric, and the historic travertine Milanese arcade behind her as soft-focus passersby stroll past in the background. Subtle authentic handheld camera micro-movement, crisp skin pores, realistic lighting continuity, one continuous shot with no cuts.

overall_soundscape:
Warm natural Milanese sidewalk café ambience: soft clink of a white porcelain espresso cup on its saucer, quiet distant Italian conversation and footsteps across cobblestones, gentle late-afternoon breeze.

non_diegetic_music:
N/A
```

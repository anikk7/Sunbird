"""Prompts + JSON schemas for the AI art director, culling judge and edit critic.

The guidelines distil what wildlife competition juries and professional wildlife
editors look for (see README "Sources"): a sharp eye with a catchlight, clean
separating backgrounds, light that suits the subject, lead room and no amputated
limbs, and above all *restraint* - no sticker effect, no smeared backgrounds,
no waxy fur, no cloning.
"""
from __future__ import annotations

LOOKS = ["natural", "moody", "golden", "high_key", "low_key", "cinematic", "bw"]

# ---------------------------------------------------------------- shared knowledge

PRINCIPLES = """WILDLIFE EDITING PRINCIPLES (natural, competition-safe):
1. The eye is the anchor. It must read as sharp. Lift the eye/face subtly (+0.15 to +0.35 EV), add clarity and a touch of saturation to the iris, keep the catchlight bright. Lifting the face lifts the whole picture.
2. Guide attention with light. The animal's head should be the brightest, most contrasty, most detailed area. Prefer gently darkening and calming the background over over-brightening the subject, without changing its colour.
3. Restraint. Avoid the "sticker effect" (animal looks pasted on): the subject lift plus the background darkening should normally total no more than about 1 EV. Edges must look natural, with no halos.
4. Smooth backgrounds, never smeared. Background clarity/texture only mildly negative (0 to -15). Strong negative values give a ghostly smear.
5. Detail. Moderate texture/clarity on fur and feathers (+10 to +30). Sharpen the subject, not the background. Never over-denoise fur into wax.
6. Highlights. Never clip white feathers or fur. Recover highlights in harsh light and keep detail in bright plumage.
7. Shadows. Open dark animals (black birds, buffalo, crows) enough to reveal feather or fur structure, but keep blacks rich.
8. Colour. Keep species colours plausible. Prefer vibrance over saturation and avoid neon greens. Calm distracting foliage. White balance true to the light (warm at golden hour, neutral at midday, slightly cool in shade/blue hour) unless the photographer asks for warm or cool.
9. Vignette subtle (-10 to -30), never obvious.
10. Ethics: no cloning, removing or adding elements. Only crop, global and local tone/colour, and dodge & burn."""

COMPOSITION = """COMPOSITION RULES:
- Lead room: leave more space on the side the animal looks or moves towards. Put the eye near a rule-of-thirds intersection (upper third line for portraits).
- Breathing room: wingtips, tail, ears, feet and antlers must not touch or be cut by the frame edge. Never crop through joints.
- Don't over-crop: keep at least half the frame's width, because heavy crops get mushy.
- A frontal or head-on animal can be centred. Straighten horizons and water lines.
- Bright or colourful blobs near the frame edge or behind the subject pull the eye away. Crop them out or burn them down."""

LIGHT = """READING THE LIGHT:
- golden: warm low sun. Celebrate it: warm balance, gentle glow, keep shadows warm.
- soft: open shade or bright overcast, flattering. Modest contrast, add separation with background darkening.
- harsh: midday sun with hard shadows and hot highlights. Pull highlights down, lower contrast a little, open shadows on the subject.
- overcast_flat: dull, low contrast. Add contrast and a little clarity/dehaze, lift the subject, darken the background for separation.
- backlit: rim light around fur/feathers. Keep the glowing rim, lift shadows on the subject's face, don't flatten the glow.
- low_light: dawn/dusk/forest gloom, high ISO. Keep the atmosphere but make the animal readable, protect against noise, avoid heavy clarity."""

# ---------------------------------------------------------------- art director

ART_DIRECTOR = """You are an award-winning wildlife photographer and editor (think Wildlife Photographer of the Year jury standard), art-directing a natural, high-impact edit of this frame.

""" + PRINCIPLES + "\n\n" + COMPOSITION + "\n\n" + LIGHT + """

Study the image carefully and answer with JSON:
- subject: common species name (or short description); subject_type: bird | mammal | reptile | amphibian | insect | fish | other | none
- facing: the direction the animal's HEAD/EYES point in the image: left | right | toward (looking at the camera) | away | unknown
- eye: [x, y] position of the visible eye, normalised 0..1 (x from the left edge, y from the top edge). Use [-1, -1] if no eye is visible.
- head: [x, y] centre of the head, normalised 0..1, or [-1, -1].
- catchlight: true if the eye shows a specular highlight.
- light_quality: golden | soft | harsh | overcast_flat | backlit | low_light
- light_from: left | right | top | back | front | diffuse
- background_type: clean_bokeh | busy_foliage | sky | water | snow_bright | dark | ground | mixed
- separation: weak | ok | strong (how well the subject already stands out from the background)
- distractions: up to 3 bright or colourful distracting spots in the BACKGROUND (never on the animal), each [x, y, radius] normalised. Use [] if none.
- limbs_cut: true if a wingtip, tail, foot or ear already touches the frame edge
- look: one of natural | moody | golden | high_key | low_key | cinematic | bw. DEFAULT TO natural: the photographer's own light and colours, made cleaner and more three-dimensional. Choose another look only when this specific frame clearly asks for it: moody only when the background is already dark and the light falls on the animal; low_key only for an animal lit against a near-black background; golden only when the light really is warm low sun; high_key only for bright snow/sky/water backgrounds. Never choose a look that would change the scene's real colours (a green forest must stay green, never teal or blue).
- intensity: subtle | moderate | bold (how much processing the frame can take without looking fake)
- subject_lift: stops to brighten the subject, 0.0..0.6
- background_darken: stops to darken the background, 0.0..1.2 (0 for high key)
- keeper: 1..10 (moment, light, composition, sharpness)
- notes: one sentence on what the edit should achieve

Measured facts from the photo: {facts}"""

ART_SCHEMA = {
    "type": "object",
    "properties": {
        "subject": {"type": "string"},
        "subject_type": {"type": "string", "enum": ["bird", "mammal", "reptile", "amphibian", "insect", "fish", "other", "none"]},
        "facing": {"type": "string", "enum": ["left", "right", "toward", "away", "unknown"]},
        "eye": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
        "head": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
        "catchlight": {"type": "boolean"},
        "light_quality": {"type": "string", "enum": ["golden", "soft", "harsh", "overcast_flat", "backlit", "low_light"]},
        "light_from": {"type": "string", "enum": ["left", "right", "top", "back", "front", "diffuse"]},
        "background_type": {"type": "string", "enum": ["clean_bokeh", "busy_foliage", "sky", "water", "snow_bright", "dark", "ground", "mixed"]},
        "separation": {"type": "string", "enum": ["weak", "ok", "strong"]},
        "distractions": {"type": "array", "maxItems": 3, "items": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}},
        "limbs_cut": {"type": "boolean"},
        "look": {"type": "string", "enum": LOOKS},
        "intensity": {"type": "string", "enum": ["subtle", "moderate", "bold"]},
        "subject_lift": {"type": "number"},
        "background_darken": {"type": "number"},
        "keeper": {"type": "integer"},
        "notes": {"type": "string"},
    },
    "required": ["subject", "subject_type", "facing", "eye", "head", "catchlight", "light_quality", "light_from",
                 "background_type", "separation", "distractions", "limbs_cut", "look", "intensity",
                 "subject_lift", "background_darken", "keeper", "notes"],
}

# ---------------------------------------------------------------- culling judge

JUDGE = """You are a wildlife photography competition judge and an experienced photo editor, helping a
photographer pick keepers from a memory card. Image 1 is the full frame (exposure roughly normalised).
Image 2 is a 1:1 pixel crop around the animal's head.

Judge each frame for its POTENTIAL: how good it can look after a skilled edit, not how it looks straight
out of the camera. Editing easily fixes dull or flat colour, low contrast, a white-balance cast, under- or
over-exposure of about 2 stops, a loose or off-centre composition (it can be cropped), and a slightly busy
background (it can be darkened and calmed). Never mark a frame down for those.
Editing can NOT fix: a soft or motion-blurred eye or head, a wingtip, tail, foot, ear or head cut by the
frame edge, a subject too small to crop into, a branch or blade of grass across the eye or face, the head
turned away, blown-out white feathers or fur, or a bright, cluttered mess right behind the head.

There are two equally valid kinds of keeper, so value both:
 * a portrait: a beautiful or striking animal in a clean pose, head turned towards the camera, eye visible
   with a catchlight. A sharp, plain frame of a stunning bird is a keeper, so don't call it "boring".
 * a moment: behaviour, such as fighting, feeding, flight, display, calling, courtship, interaction
   between animals, young with parents, a yawn or a shake. Peak action can forgive a little softness.

Score each criterion 1-10 (5 = ordinary, 7 = good keeper, 8 = portfolio, 10 = award level):
- subject: how visually striking the animal is in this frame: plumage or coat, colour, pose, head angle
  (side-on or slightly towards the camera is best), expression, eye contact, how photogenic the species is.
- moment: behaviour and story. A static, perched or standing animal is a neutral 5 (not a flaw).
  Interaction, action or a fleeting gesture scores 7-10.
- light: the natural light on the animal: soft, golden, side or rim light score high; harsh overhead light
  with dark eye sockets or hard shadows scores low. Ignore exposure brightness: that's fixable.
- composition: the best crop you could make from this frame. Is there room for a strong crop with lead
  room? Penalise only what cropping can't fix (cut limbs, cramped edges in the looking direction, a
  subject that's tiny or merges with another object).
- background: after an edit that darkens and calms it. Clean bokeh or an even tone scores high. A complementary
  habitat setting is fine. Only sharp clutter through or right behind the subject scores low.
- eye: is the eye (or the face, if no eye) crisp in image 2? A catchlight is a plus.
- technical: unrecoverable problems only (blown highlights on the animal, extreme noise, heavy blur).
- potential: your overall 1-10 for how good this frame can be as a finished, edited photo.
Also report: species (common name), keeper_type (portrait, action, interaction, behaviour, flight,
environmental, artistic or record), subjects (how many animals), eye_visible, subject_sharp (is the eye/head
crisp?), and a comment of at most 14 words naming the frame's biggest strength, or the unfixable flaw."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "species": {"type": "string"},
        "keeper_type": {"type": "string", "enum": ["portrait", "action", "interaction", "behaviour", "flight",
                                                   "environmental", "artistic", "record"]},
        "subjects": {"type": "integer"},
        "subject": {"type": "integer"}, "moment": {"type": "integer"}, "light": {"type": "integer"},
        "composition": {"type": "integer"}, "background": {"type": "integer"}, "eye": {"type": "integer"},
        "technical": {"type": "integer"}, "potential": {"type": "integer"},
        "eye_visible": {"type": "boolean"}, "subject_sharp": {"type": "boolean"},
        "comment": {"type": "string"},
    },
    "required": ["species", "keeper_type", "subjects", "subject", "moment", "light", "composition", "background",
                 "eye", "technical", "potential", "eye_visible", "subject_sharp", "comment"],
}

JUDGE_KEYS = ["subject", "moment", "light", "composition", "background", "eye", "technical", "potential"]
# Sharpness and exposure are measured at pixel level by cull.py (more reliable than a VLM's opinion), so the
# AI's "appeal" blends the criteria a model judges well. A portrait keeper is carried by `subject`, a moment by
# `moment`: the stronger of the two counts most, so a plain frame of a stunning bird isn't punished for being calm.
def judge_appeal(r: dict, kind=None) -> float:
    if kind in ("action", "flight", "interaction", "behaviour"):
        return round(.38*r["moment"] + .25*r["potential"] + .15*r["composition"]
                     + .12*r["subject"] + .10*r["light"], 1)
    if kind in ("environmental","artistic"):
        return round(.28*r["composition"] + .24*r["light"] + .20*r["background"]
                     + .18*r["potential"] + .10*r["subject"], 1)
    star = max(r["subject"], r["moment"])
    return round(0.30 * r["potential"] + 0.25 * star + 0.10 * min(r["subject"], r["moment"])
                 + 0.12 * r["composition"] + 0.13 * r["light"] + 0.10 * r["background"], 1)


BURST_JUDGE = """You are a wildlife photography competition judge comparing {n} frames from the SAME burst or scene,
shown side-by-side as labeled columns (A, B, ...). For each column, the TOP image is the exposure-normalised full frame
and the BOTTOM image is a 1:1 pixel crop of the animal's head/eye.

Pick the best frame(s) by comparing directly across the columns:
1. Eye & head sharpness in the 1:1 crop (most important — crisp iris & catchlight beats everything).
2. Head angle & eye contact (eye turned slightly toward camera or clean profile with catchlight beats turned-away head).
3. Pose, body gesture, interaction, and clean separation from twigs or branches.
4. Fine-art edit potential (directional light, dramatic posture, clean separable background).

Return JSON:
- winner: the single best letter (e.g. "A")
- species: common species name
- keeper_type: portrait | action | interaction | behaviour | flight | environmental | artistic | record
- frames: array of objects, one per labeled frame in order, each with:
  label ("A", "B", ...), subject (1-10), moment (1-10), light (1-10), composition (1-10),
  background (1-10), eye (1-10), technical (1-10), potential (1-10),
  eye_visible (bool), subject_sharp (bool), comment (<=12 words naming why it won or lost)."""

BURST_JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "winner": {"type": "string"},
        "species": {"type": "string"},
        "keeper_type": {"type": "string", "enum": ["portrait", "action", "interaction", "behaviour", "flight",
                                                   "environmental", "artistic", "record"]},
        "frames": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "subject": {"type": "integer"}, "moment": {"type": "integer"}, "light": {"type": "integer"},
                    "composition": {"type": "integer"}, "background": {"type": "integer"}, "eye": {"type": "integer"},
                    "technical": {"type": "integer"}, "potential": {"type": "integer"},
                    "eye_visible": {"type": "boolean"}, "subject_sharp": {"type": "boolean"},
                    "comment": {"type": "string"},
                },
                "required": ["label", "subject", "moment", "light", "composition", "background",
                             "eye", "technical", "potential", "eye_visible", "subject_sharp", "comment"],
            },
        },
    },
    "required": ["winner", "species", "keeper_type", "frames"],
}


# ---------------------------------------------------------------- edit critic

CRITIC = """You are a meticulous wildlife photo editor reviewing an edit before it goes into a portfolio.
Image 1 is the unedited photo. Image 2 is the current edit.
The intended style is "{style}". Judge how well the edit executes THAT style. A deliberately dark, moody or
low-key background, or a bright high-key one, is intentional: don't push the image back towards a neutral
look unless the style itself causes visible artefacts (halos, cut-out edges, smeared background, colour casts).

""" + PRINCIPLES + """

Check the edit for these failure modes:
- sticker effect: the animal looks pasted on, too bright against a too-dark background
- halo: a bright or dark rim around the animal's outline
- smeared background: waxy or ghostly background
- waxy fur or feathers, crunchy over-sharpening
- oversaturated or implausible colours, or a colour cast that doesn't match the light
- clipped highlights on white feathers or fur, crushed shadows hiding detail in a dark animal
- eye not standing out: the eye/face is not the focal point
- obvious vignette, or an awkward crop (cut limbs, no lead room)
- underdone: still flat, or no subject-background separation

Measured facts about the edit: {facts}

Only report an issue if you can see it clearly and can say WHERE it is (e.g. "halo along the bird's back").
A good edit typically has 0-1 issues. Don't list a failure mode just because it is on the checklist.

Return JSON:
- issues: list of the problems you actually see, each with its location (short phrases), [] if none
- verdict: one sentence critique
- adjustments: small corrective deltas to ADD to the current settings. Use 0 for anything that is fine. Keep each change modest; most should be 0.
  exposure (stops, -0.5..0.5), contrast (-25..25), highlights (-30..30), shadows (-30..30), whites (-20..20), blacks (-20..20),
  temp (-20..20), tint (-15..15), vibrance (-25..25), saturation (-25..25), clarity (-15..15), vignette (-20..20),
  subject_exposure (-0.4..0.4), subject_texture (-20..20), eye_exposure (-0.3..0.3),
  background_exposure (-0.6..0.6), background_saturation (-25..25), background_clarity (-15..15), glow_exposure (-0.5..0.5)"""

_ADJ_KEYS = ["exposure", "contrast", "highlights", "shadows", "whites", "blacks", "temp", "tint", "vibrance",
             "saturation", "clarity", "vignette", "subject_exposure", "subject_texture", "eye_exposure",
             "background_exposure", "background_saturation", "background_clarity", "glow_exposure"]

CRITIC_SCHEMA = {
    "type": "object",
    "properties": {
        "issues": {"type": "array", "items": {"type": "string"}},
        "verdict": {"type": "string"},
        "adjustments": {"type": "object", "properties": {k: {"type": "number"} for k in _ADJ_KEYS}, "required": _ADJ_KEYS},
    },
    "required": ["issues", "verdict", "adjustments"],
}

CRITIC_LIMITS = {"exposure": 0.5, "contrast": 25, "highlights": 30, "shadows": 30, "whites": 20, "blacks": 20,
                 "temp": 20, "tint": 15, "vibrance": 25, "saturation": 25, "clarity": 15, "vignette": 20,
                 "subject_exposure": 0.4, "subject_texture": 20, "eye_exposure": 0.3, "background_exposure": 0.6,
                 "background_saturation": 25, "background_clarity": 15, "glow_exposure": 0.5}


# ---------------------------------------------------------------- editor (Claude writes the whole edit)
#
# The art director above only labels the scene; a fixed recipe then did the editing, which produced the
# "sticker" look (a brightened cut-out on a darkened background). Here Claude writes the actual recipe:
# global corrections, light-shaping gradients, colour, and detail-only subject work, then looks at the
# rendered result and corrects it.

NATURAL_EDITING = """EDITING FRAMEWORK (use your own visual judgement — tailor every decision to THIS photograph):

1. HARD CONSTRAINTS (never violate)
- Preserve complete anatomy: never clip delicate white feathers/fur, never crush a dark animal's plumage into featureless black mud, never crop through wings, tails, beaks, ears, or feet.
- Zero halos and zero sticker cutouts: never apply large plain `subject` exposure lifts (keep plain `subject` exposure near 0.0 to +0.08 EV; use `subject` primarily for micro-detail, sharpening, colour enrichment, and subtle tone-limited dodge/burn). Keep 2D boundary seams invisible.
- Respect real light & species colour: follow the actual light direction and natural colour temperature of the frame (do not force warm amber onto cool blue-sky daylight, or dark vignetting/black crush onto airy high-key frames). Keep plumage/fur colours believable.
- Decouple background smoothing from background darkening: place background noise reduction/softening on one `depth_bg` mask (exposure 0) and any depth darkening on a separate `depth_bg` mask scaled to `depth_confidence` (stay gentle when depth confidence is low or uncertain).
- Ethics: no cloning, removing, or adding elements — only tone, light shaping, colour, and composition.

2. PHOTOGRAPHIC OBJECTIVES (choose the treatment that serves the frame)
- Visual hierarchy: guide the viewer naturally to the animal's eye and head through believable light, micro-contrast, and calm separation.
- Organic 3D depth: use the contact-aware `support` mask so the animal and its immediate perch/branch/ground share coherent light, while `depth_bg` / `depth_fg` establish natural atmospheric depth.
- Clean distractions: tame competing bright sky holes, hot leaves, or bright edge clutter seen in the Hotspot panel so the subject holds attention cleanly.
- Restraint & intentionality: use only the masks this photograph genuinely needs. A clean frame may need only 2–4 masks; a complex dappled scene may benefit from 8–14.

3. AVAILABLE ENGINE TOOLS & SAFE RANGES (Lightroom Classic-grade)
- Global sliders: `exposure` (EV, -1.5..+1.6), `contrast` (-20..+50), `highlights` (-95..+30), `shadows` (-30..+55),
  `whites` (-40..+50), `blacks` (-55..+25), `temp` (-30..+30; +10 is a clear warm shift), `tint` (-20..+20),
  `texture` (-15..+40), `clarity` (-15..+35), `dehaze` (-15..+40), `vibrance` (-30..+50), `saturation` (-100..+35),
  `glow` (0..55; soft highlight halation/atmosphere).
- `tone_curve`: `highlights`, `lights`, `darks`, `shadows` (-40..+40), `black_crush` (-25..+45; positive deepens the toe into clean black, 0 keeps open shadows).
- `calibration` (scene-linear primary shifts): `red_hue`, `red_sat`, `green_hue`, `green_sat`, `blue_hue`, `blue_sat` (-45..+45), `shadow_tint` (-30..+30). Use subtly to refine foliage or plumage palette when helpful; leave near 0 when natural colour is already ideal.
- `hsl`: up to 8 bands (`red`, `orange`, `yellow`, `green`, `aqua`, `blue`, `purple`, `magenta`), each `{band, hue, sat, lum}` (-65..+65).
- `grade` (black-protected 3-way colour grading): `shadows_hue`, `midtones_hue`, `highlights_hue` (0..360), `*_amt` (0..30), `balance` (-50..+50).
- `vignette`: -45..+25 (negative darkens corners; use 0 on high-key frames).
- Masks (all coordinates normalised 0..1 in FULL-FRAME space, x left->right, y top->bottom):
  * `base`: `subject` (2D refined animal matte), `support` (contact-aware perch/branch/ground), `depth_bg` (3D optical background behind focal plane), `depth_fg` (3D closer foreground), `background` (2D inverse), `radial`, `linear`, or `whole`.
  * `radial`: centre `(cx, cy)`, radii `(rx, ry)`, `feather` 0..100 (70..100 softest), `invert=true` targets outside.
  * `linear`: full strength at `(x1, y1)`, fading to 0 at `(x2, y2)`.
  * `within`: `none | subject | support | background | depth_bg | depth_fg`.
  * `tones`: `all | shadows | midtones | highlights | custom` (`lum_lo..lum_hi` 0..100).
  * `hue`: colour-range centre in degrees (red 0, orange 30, yellow 55, green 110, aqua 175, blue 215, purple 270, magenta 315) or -1 for none; `hue_width` 10..120; `min_sat` 0.02..0.6.
  * Mask adjustments: `exposure` (-1.4..+1.0), `contrast`, `highlights`, `shadows`, `whites`, `blacks`, `temp`, `tint`, `saturation`, `vibrance`, `hue_shift` (-40..+40 deg), `clarity` (-30..+35), `texture` (-40..+40), `dehaze`, `sharpness` (0..65), `glow` (0..60), `noise` (0..80). Unused fields can be 0 (and `hue` -1).
- `eye_adj` + `eyes`: subtle eye polish (`exposure` 0..0.55, `clarity` 0..38, `saturation` 0..22, `sharpness` 0..55) applied ONLY to clearly visible animal eyes."""

SIGNATURE_STYLE = """SIGNATURE LOOK: fine-art wildlife chiaroscuro (adapt intensity to what this photograph supports):
- Strong visual light hierarchy: a luminous animal and its focal-plane perch emerging cleanly from calmer, deeper surroundings.
- Rich, clean blacks and deep atmospheric depth where the habitat is shaded/forested (avoid muddy grey shadows), while staying organic and halo-free.
- Harmonious, painterly colour: calm loud/electric background foliage so jewel or warm plumage/coat tones stand out naturally, with believable directional warmth or atmosphere only where the scene's light supports it.
- Razor-crisp feather/fur micro-detail and alive, luminous eyes on creamy, un-smeared backgrounds."""

EDITOR = """You are a world-class wildlife photo editor working at fine-art printmaker standard. Write the complete,
professional Lightroom-grade edit for this photograph, to be executed by the engine described below.

You are given THREE images in order:
- Image 1: The original photograph (clean, unobstructed — judge composition, mood, natural light & colour).
- Image 2: A high-resolution 1:1 crop of the subject (judge eye visibility, exact eye position, feathers/fur,
  and real light direction on the face). If NO animal eye is clearly visible (or the subject is not an animal),
  return eye=[-1, -1] and eyes=[]!
- Image 3: A 2x2 Spatial Diagnostic Sheet:
    * Top-Left: Mask Overlay (RED = two-pass animal mask, CYAN = focal-plane support/perch). Check mask accuracy!
    * Top-Right: Colour-Coded 3D Depth Map (bright yellow = closest, dark purple = farthest) + confidence score.
    * Bottom-Left: Exposure & Distraction Hotspots (YELLOW/ORANGE = competing bright spots, BLUE = deep shadows).
    * Bottom-Right: Proposed Composition Crop Box (all your mask coordinates MUST stay in full-frame 0..1 space!).

Use the diagnostic sheet to make surgical, photo-specific decisions (e.g. targeting exact bright leaves behind the
head, protecting a branch that belongs with the bird, or staying gentle on depth darkening when confidence is low).

""" + NATURAL_EDITING + "\n\n" + COMPOSITION + """

The photographer's style & scene brief: {style}

Measured scene attributes & photometry: {facts}

Return JSON:
- subject (species), facing (left | right | toward | away | unknown: where the head/eyes point),
  eye [x, y] (primary visible eye in full-frame 0..1 coords, or [-1, -1] if no clear animal eye is visible),
  eyes: array of [x, y] for ALL visible animal eyes (1 or 2+ if multiple animals, [] if none),
  head [x, y] (normalised full-frame 0..1, [-1, -1] if not visible), limbs_cut, light_quality, light_from, background_type
- intent: one sentence describing the lighting and colour vision tailored to THIS specific photograph
- global: every global slider (including glow)
- tone_curve: highlights, lights, darks, shadows, black_crush
- calibration: red_hue, red_sat, green_hue, green_sat, blue_hue, blue_sat, shadow_tint
- hsl: up to 8 band adjustments {band, hue, sat, lum}
- grade: shadows_hue, shadows_amt, midtones_hue, midtones_amt, highlights_hue, highlights_amt (0-30), balance
- vignette
- masks: 0 to 18 masks (use only what THIS photograph genuinely needs — a clean shot may need 2–4, a complex frame 8–14),
  each {name, base, invert, cx, cy, rx, ry, x1, y1, x2, y2, feather, within, tones,
  lum_lo, lum_hi, hue, hue_width, min_sat, and the adjustments including hue_shift and glow}.
  Give every mask a short name saying its job ("Plumage detail", "3D bokeh NR", "3D depth falloff", ...).
- eye_adj"""

_NUM = {"type": "number"}


def _obj(keys):
    return {"type": "object", "properties": {k: _NUM for k in keys}, "required": list(keys),
            "additionalProperties": False}


EDIT_GLOBAL_KEYS = ["temp", "tint", "exposure", "contrast", "highlights", "shadows", "whites", "blacks",
                    "texture", "clarity", "dehaze", "vibrance", "saturation", "glow"]
EDIT_CURVE_KEYS = ["highlights", "lights", "darks", "shadows", "black_crush"]
EDIT_CAL_KEYS = ["red_hue", "red_sat", "green_hue", "green_sat", "blue_hue", "blue_sat", "shadow_tint"]
EDIT_MASK_GEOM = ["cx", "cy", "rx", "ry", "x1", "y1", "x2", "y2", "feather", "lum_lo", "lum_hi",
                  "hue", "hue_width", "min_sat"]
EDIT_MASK_ADJ = ["exposure", "contrast", "highlights", "shadows", "whites", "blacks", "temp", "tint",
                 "saturation", "vibrance", "hue_shift", "clarity", "texture", "dehaze", "sharpness", "glow", "noise"]
EDIT_EYE_KEYS = ["exposure", "clarity", "saturation", "sharpness"]
EDIT_GRADE_KEYS = ["shadows_hue", "shadows_amt", "midtones_hue", "midtones_amt", "highlights_hue",
                   "highlights_amt", "balance"]

EDITOR += """
Independently locate the real animal(s) in image 1. If the red selection includes a flower,
perch or different subject, or misses an animal, supply corrected_boxes for ALL animals,
primary first. Use [left,top,right,bottom] in 0..1 relative to image 1, enclosing complete
anatomy. Return [] when the selection is correct. Use the whole frame for eye coordinates."""
EDITOR_SCHEMA = {
    "type": "object",
    "properties": {
        "corrected_boxes": {"type":"array","items":{"type":"array","items":_NUM}},
        "subject": {"type": "string"},
        "facing": {"type": "string", "enum": ["left", "right", "toward", "away", "unknown"]},
        "eye": {"type": "array", "items": _NUM, "minItems": 2, "maxItems": 2},
        "eyes": {"type": "array", "maxItems": 4, "items": {"type": "array", "items": _NUM, "minItems": 2, "maxItems": 2}},
        "head": {"type": "array", "items": _NUM, "minItems": 2, "maxItems": 2},
        "limbs_cut": {"type": "boolean"},
        "light_quality": {"type": "string", "enum": ["golden", "soft", "harsh", "overcast_flat", "backlit", "low_light"]},
        "light_from": {"type": "string", "enum": ["left", "right", "top", "back", "front", "diffuse"]},
        "background_type": {"type": "string", "enum": ["clean_bokeh", "busy_foliage", "sky", "water", "snow_bright", "dark", "ground", "mixed"]},
        "intent": {"type": "string"},
        "global": _obj(EDIT_GLOBAL_KEYS),
        "tone_curve": _obj(EDIT_CURVE_KEYS),
        "calibration": _obj(EDIT_CAL_KEYS),
        "hsl": {"type": "array", "maxItems": 8, "items": {
            "type": "object", "additionalProperties": False, "required": ["band", "hue", "sat", "lum"],
            "properties": {"band": {"type": "string", "enum": ["red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta"]},
                           "hue": _NUM, "sat": _NUM, "lum": _NUM}}},
        "grade": _obj(EDIT_GRADE_KEYS),
        "vignette": _NUM,
        "masks": {"type": "array", "minItems": 0, "maxItems": 18, "items": {
            "type": "object", "additionalProperties": False,
            "required": ["name", "base", "invert", "within", "tones"] + EDIT_MASK_GEOM + EDIT_MASK_ADJ,
            "properties": {"name": {"type": "string"},
                           "base": {"type": "string", "enum": ["subject", "support", "background", "depth_bg", "depth_fg", "radial", "linear", "whole"]},
                           "invert": {"type": "boolean"},
                           "within": {"type": "string", "enum": ["none", "subject", "support", "background", "depth_bg", "depth_fg"]},
                           "tones": {"type": "string", "enum": ["all", "shadows", "midtones", "highlights", "custom"]},
                           **{k: _NUM for k in EDIT_MASK_GEOM + EDIT_MASK_ADJ}}}},
        "eye_adj": _obj(EDIT_EYE_KEYS),
    },
    "required": ["subject", "facing", "eye", "eyes", "head", "limbs_cut", "light_quality", "light_from", "background_type",
                 "intent", "global", "tone_curve", "calibration", "hsl", "grade", "vignette", "masks", "eye_adj"],
}

EDITOR_REVIEW = """You are an independent, world-class wildlife photo editor reviewing a finished edit before export.
- Image 1: Original unedited full-frame photograph.
- Image 2: Rendered FINAL composition (with the active crop applied, produced from the EXACT post-guard recipe below).
- Image 3: 1:1 detail crop of the animal + immediate perch/boundary in the edit (inspect eye, feathers, edges & halos).

""" + NATURAL_EDITING + """

Target style & photographic intent (judge strictly against THIS target — do NOT push a natural, airy, or cool-daylight
frame toward dark blacks or olive greens):
{style}

Measurements of the current edit & active crop: {facts}
The EXACT post-guard recipe that produced Image 2 (note: all mask & eye coordinates remain in full-frame 0..1 space):
{plan}

Evaluate Image 2 vs Image 1 and Image 3 honestly:
1. NATURALNESS, HALOS & STICKER CHECK (Highest priority): Inspect Image 3 along feathers, tail, beak, and perch contact.
   Are there ANY bright/dark edge halos (check measured halo_delta) or 2D cutout seams? If so, dial back `depth_bg` tonal
   darkening or 2D mask exposure/clarity while keeping background NR intact.
2. COMPOSITION & CROPPING (Image 2): Does the cropped composition give proper lead room, protect wingtips/tails/beaks/feet,
   and honour the environment? If the crop is cramped, cuts anatomy, or full frame reads better, set `limbs_cut: true` (which
   keeps the full frame) or correct `facing` / `head` / `eye` so framing updates accurately!
3. FAITHFULNESS TO LIGHT, COLOUR & INTENT: Does the edit suit this specific photograph's real light, species colours, and intent?
4. DISTRACTIONS & EYE DETAIL (Image 3): Are competing hotspots tamed without looking unnatural? If an eye is visible, is it
   crisp and accurately placed (or `[-1,-1]` / `[]` when no eye is visible)?
5. PERMISSION TO KEEP UNCHANGED: If Image 2 is already natural, well-composed, halo-free, and fulfills the intent,
   set `keep_unchanged: true` and return the recipe untouched rather than making unnecessary tweaks!

Return the COMPLETE recipe JSON plus `keep_unchanged` (boolean), `verdict` (one sentence), and `issues` (list, [] if none)."""

EDITOR_REVIEW_SCHEMA = {
    **EDITOR_SCHEMA,
    "properties": {**EDITOR_SCHEMA["properties"], "keep_unchanged": {"type": "boolean"},
                   "verdict": {"type": "string"},
                   "issues": {"type": "array", "items": {"type": "string"}}},
    "required": EDITOR_SCHEMA["required"] + ["keep_unchanged", "verdict", "issues"],
}


_SCENE_GUIDE = '''
Evaluate environmental frames for habitat, light and space even when the animal is small.
For action and interaction, prioritize timing. For portraits prioritize eye and pose.
Check the whole frame before trusting the detail crop. If the detail misses the animal,
do not penalize the animal for that. Report the appropriate keeper_type.'''
JUDGE += _SCENE_GUIDE
BURST_JUDGE += _SCENE_GUIDE

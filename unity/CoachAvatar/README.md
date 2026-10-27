# Coach Avatar for Unity

Drop-in scripts that show the Python server's adaptive encouragement in Unity. A coach avatar speaks each line, and a UI banner shows it.

```
Flask /get_status ──► FitnessCoachClient ──► EncouragementBanner (text, colored by situation)
      /encouragement_audio/<id> ─┘         └► CoachAvatar (voice, lip flap, gesture, faces player)
```

## Requirements
- Unity 2020.3 or newer (uses `UnityWebRequest.Result`)
- TextMeshPro (built in)
- `OPENAI_API_KEY` in the server's `.env` for the avatar's voice. Without a key the banner still works, and the lines fall back to the built-in text.

## Setup
1. Copy this `CoachAvatar` folder into your project's `Assets/`.
2. **Client:** add an empty GameObject `FitnessCoach` with `FitnessCoachClient`, and set `serverUrl`.
   - Unity on the same PC: `http://127.0.0.1:5000`.
   - Standalone headset (Quest/VIVE Focus): use the PC's LAN IP. Start Flask with `app.run(host="0.0.0.0", ...)` and allow port 5000 in Windows Firewall. On Android, plain `http://` also needs *Player Settings → Allow downloads over HTTP*.
3. **Banner:** create a Canvas (World Space for VR, placed about 2 m in front of the player). Add a child panel with `CanvasGroup`, an `Image` and a `TextMeshProUGUI`, then add `EncouragementBanner` and assign the client, text and background.
4. **Avatar:** import any humanoid character, e.g. a Ready Player Me or Mixamo model, or a VRoid model through UniVRM. On its root:
   - Add an `AudioSource`. For VR, set Spatial Blend to 1 so the voice comes from the coach.
   - Add `CoachAvatar` and assign the client.
   - Optional: assign its `Animator`. Add Trigger parameters `Reassure`, `ThumbsUp`, `Cheer` and a Bool `Talking`, and wire them to clips (Mixamo has free "Thumbs Up", "Clapping", "Talking" and "Agreeing" clips). You can rename them in the inspector; leave any name blank to skip it.
   - Optional: assign the face `SkinnedMeshRenderer` and its mouth-open blendshape for lip flap. Ready Player Me uses `jawOpen` or `viseme_aa`, VRoid uses `Fcl_MTH_A`.

## What the user sees
| Server situation | Banner | Avatar gesture | Voice delivery |
|---|---|---|---|
| `slowing` | blue, "Take your time" | Reassure | calm, slower |
| `consistent` | green, "Steady pace" | ThumbsUp | upbeat |
| `final_rep` | orange, "Final rep" | Cheer | high energy |

The voice is OpenAI TTS (`gpt-4o-mini-tts`), and its tone instructions change per situation. Change the voice with `OPENAI_TTS_VOICE` in `.env`. Audio is generated only when Unity asks for it, so the browser UI costs nothing extra. Set `fetchVoice` off on the client to run text-only.

## Notes
- If the browser page is also open, it speaks the same line through its own voice. Turn off its 🔊 toggle, or close the page, when using Unity. The toggle disables encouragement on the server for both.
- `FitnessCoachClient.LatestStatus` exposes reps and sets, in case other UI wants them.

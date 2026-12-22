using System.Collections;
using TMPro;
using UnityEngine;
using UnityEngine.UI;

namespace FitnessCoach
{
    /// <summary>
    /// UI feedback for encouragement lines: a banner (screen-space or a
    /// world-space canvas in VR) that fades in with the message, tinted by
    /// situation, and fades out when the avatar finishes speaking.
    ///
    /// Hierarchy: CanvasGroup (this) > Image background + TextMeshProUGUI text.
    /// </summary>
    [RequireComponent(typeof(CanvasGroup))]
    public class EncouragementBanner : MonoBehaviour
    {
        public FitnessCoachClient client;
        public TextMeshProUGUI messageText;
        public Image background;
        [Tooltip("Optional small label such as 'Steady pace'.")]
        public TextMeshProUGUI situationLabel;

        [Header("Timing")]
        public float fadeSeconds = 0.25f;
        [Tooltip("How long to show a line with no voice clip.")]
        public float textOnlySeconds = 4f;
        [Tooltip("Extra time after the voice clip ends.")]
        public float holdAfterVoice = 0.75f;

        [Header("Colors per situation")]
        public Color slowingColor = new Color(0.20f, 0.45f, 0.85f, 0.85f);    // calm blue
        public Color consistentColor = new Color(0.15f, 0.65f, 0.35f, 0.85f); // green
        public Color finalRepColor = new Color(0.90f, 0.40f, 0.10f, 0.90f);   // orange
        public Color setCompleteColor = new Color(0.55f, 0.25f, 0.70f, 0.90f); // purple
        public Color defaultColor = new Color(0.10f, 0.10f, 0.10f, 0.80f);

        CanvasGroup _group;
        Coroutine _routine;

        void Awake()
        {
            _group = GetComponent<CanvasGroup>();
            _group.alpha = 0f;
        }

        void OnEnable() { if (client) client.OnEncouragement += Show; }
        void OnDisable() { if (client) client.OnEncouragement -= Show; }

        public void Show(Encouragement enc)
        {
            messageText.text = enc.Message;
            if (background) background.color = ColorFor(enc.Situation);
            if (situationLabel) situationLabel.text = LabelFor(enc.Situation);

            float visible = enc.Voice ? enc.Voice.length + holdAfterVoice : textOnlySeconds;
            if (_routine != null) StopCoroutine(_routine);
            _routine = StartCoroutine(Run(visible));
        }

        IEnumerator Run(float visible)
        {
            yield return Fade(1f);
            yield return new WaitForSeconds(visible);
            yield return Fade(0f);
            _routine = null;
        }

        IEnumerator Fade(float target)
        {
            float start = _group.alpha, t = 0f;
            while (t < fadeSeconds)
            {
                t += Time.deltaTime;
                _group.alpha = Mathf.Lerp(start, target, t / fadeSeconds);
                yield return null;
            }
            _group.alpha = target;
        }

        Color ColorFor(EncouragementSituation s)
        {
            switch (s)
            {
                case EncouragementSituation.Slowing: return slowingColor;
                case EncouragementSituation.Consistent: return consistentColor;
                case EncouragementSituation.FinalRep: return finalRepColor;
                case EncouragementSituation.SetComplete: return setCompleteColor;
                default: return defaultColor;
            }
        }

        static string LabelFor(EncouragementSituation s)
        {
            switch (s)
            {
                case EncouragementSituation.Slowing: return "Take your time";
                case EncouragementSituation.Consistent: return "Great pace";
                case EncouragementSituation.FinalRep: return "Almost there";
                case EncouragementSituation.SetComplete: return "Set complete";
                default: return "";
            }
        }
    }
}

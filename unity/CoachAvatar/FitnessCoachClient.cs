using System;
using System.Collections;
using UnityEngine;
using UnityEngine.Networking;

namespace FitnessCoach
{
    /// <summary>
    /// Fatigue-aware encouragement states sent by the Python server.
    /// Member names kept from the earlier pace-only coach so Inspector fields keep their values:
    /// Slowing = slowing_down, Consistent = performing_well, FinalRep = struggling_final.
    /// </summary>
    public enum EncouragementSituation { Unknown, Slowing, Consistent, FinalRep, SetComplete }

    /// <summary>One encouragement line, plus its voice clip if the server could synthesize one.</summary>
    public class Encouragement
    {
        public int TriggerId;
        public string Message;
        public EncouragementSituation Situation;
        public AudioClip Voice; // null -> show text only
    }

    /// <summary>
    /// Polls the Flask server's /get_status, and whenever a new adaptive
    /// encouragement line appears, downloads its voice from
    /// /encouragement_audio/&lt;trigger_id&gt; and raises OnEncouragement.
    ///
    /// Put one in the scene, then point EncouragementBanner and CoachAvatar at it.
    /// </summary>
    public class FitnessCoachClient : MonoBehaviour
    {
        [Tooltip("Flask server base URL. Use the PC's LAN IP (and run Flask with host=0.0.0.0) for a standalone headset.")]
        public string serverUrl = "http://127.0.0.1:5000";

        [Tooltip("Seconds between /get_status polls.")]
        public float pollInterval = 0.5f;

        [Tooltip("Fetch the spoken clip (in the active human/AI voice condition). Off = text only.")]
        public bool fetchVoice = true;

        /// <summary>Raised once per new encouragement line (voice already downloaded if available).</summary>
        public event Action<Encouragement> OnEncouragement;

        /// <summary>Latest raw status, for anything else in the scene that wants reps/sets.</summary>
        public StatusResponse LatestStatus { get; private set; }

        int _lastTriggerId;
        bool _primed;

        [Serializable]
        public class StatusResponse
        {
            public bool exercise_running;
            public string exercise_name;
            public int current_reps;
            public int rep_goal;
            public int current_set;
            public int total_sets;
            public bool encouragement_enabled;
            public bool encouragement_pending;
            public string encouragement_message;
            public string encouragement_situation;
            public int encouragement_trigger_id;
        }

        void OnEnable() => StartCoroutine(PollLoop());

        IEnumerator PollLoop()
        {
            var wait = new WaitForSeconds(pollInterval);
            while (enabled)
            {
                yield return PollOnce();
                yield return wait;
            }
        }

        IEnumerator PollOnce()
        {
            using (var req = UnityWebRequest.Get(serverUrl + "/get_status"))
            {
                req.timeout = 3;
                yield return req.SendWebRequest();
                if (req.result != UnityWebRequest.Result.Success)
                    yield break;

                StatusResponse status;
                try { status = JsonUtility.FromJson<StatusResponse>(req.downloadHandler.text); }
                catch (Exception e) { Debug.LogWarning($"[FitnessCoach] Bad status JSON: {e.Message}"); yield break; }
                LatestStatus = status;

                // Don't replay whatever line was already showing when Unity connected.
                if (!_primed)
                {
                    _primed = true;
                    _lastTriggerId = status.encouragement_trigger_id;
                    yield break;
                }

                int id = status.encouragement_trigger_id;
                if (!status.encouragement_enabled || id == 0 || id == _lastTriggerId)
                    yield break;
                if (string.IsNullOrEmpty(status.encouragement_message))
                    yield break; // AI line still generating - try again next poll

                _lastTriggerId = id;
                var enc = new Encouragement
                {
                    TriggerId = id,
                    Message = status.encouragement_message,
                    Situation = ParseSituation(status.encouragement_situation),
                };

                if (fetchVoice)
                    yield return FetchVoice(enc);

                // A newer line may have arrived while the audio downloaded; still deliver this
                // one - the avatar/banner simply get interrupted by the next.
                OnEncouragement?.Invoke(enc);
            }
        }

        IEnumerator FetchVoice(Encouragement enc)
        {
            using (var req = UnityWebRequest.Get($"{serverUrl}/encouragement_audio/{enc.TriggerId}"))
            {
                req.timeout = 10;
                yield return req.SendWebRequest();
                if (req.result != UnityWebRequest.Result.Success)
                    yield break; // 404 = clip not generated for this voice condition, text only

                int sampleRate = 24000;
                int.TryParse(req.GetResponseHeader("X-Sample-Rate"), out sampleRate);
                if (sampleRate <= 0) sampleRate = 24000;
                enc.Voice = PcmToClip(req.downloadHandler.data, sampleRate, "coach_" + enc.TriggerId);
            }
        }

        /// <summary>16-bit signed little-endian mono PCM -> AudioClip.</summary>
        static AudioClip PcmToClip(byte[] pcm, int sampleRate, string name)
        {
            if (pcm == null || pcm.Length < 2) return null;
            int count = pcm.Length / 2;
            var samples = new float[count];
            for (int i = 0; i < count; i++)
                samples[i] = (short)(pcm[2 * i] | (pcm[2 * i + 1] << 8)) / 32768f;

            var clip = AudioClip.Create(name, count, 1, sampleRate, false);
            clip.SetData(samples, 0);
            return clip;
        }

        static EncouragementSituation ParseSituation(string s)
        {
            switch (s)
            {
                case "slowing_down": return EncouragementSituation.Slowing;
                case "performing_well": return EncouragementSituation.Consistent;
                case "struggling_final": return EncouragementSituation.FinalRep;
                case "set_complete": return EncouragementSituation.SetComplete;
                default: return EncouragementSituation.Unknown;
            }
        }
    }
}

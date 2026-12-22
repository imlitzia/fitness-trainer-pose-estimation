using UnityEngine;

namespace FitnessCoach
{
    /// <summary>
    /// A coach character that delivers encouragement lines: plays the voice
    /// clip, moves its mouth with the audio, plays a gesture per situation,
    /// and turns to face the player.
    ///
    /// Works with any humanoid rig. Everything except the AudioSource is
    /// optional - leave a field empty and that part is skipped.
    /// </summary>
    [RequireComponent(typeof(AudioSource))]
    public class CoachAvatar : MonoBehaviour
    {
        public FitnessCoachClient client;

        [Header("Gestures (Animator trigger names; leave blank to skip)")]
        public Animator animator;
        public string slowingTrigger = "Reassure";   // e.g. calm nod / open palms
        public string consistentTrigger = "ThumbsUp";
        public string finalRepTrigger = "Cheer";     // e.g. fist pump / clap
        public string setCompleteTrigger = "Cheer";  // e.g. applause
        [Tooltip("Animator bool held true while the coach is speaking (talking idle).")]
        public string talkingBool = "Talking";

        [Header("Mouth (blendshape lip flap driven by voice loudness)")]
        public SkinnedMeshRenderer faceMesh;
        [Tooltip("Blendshape name for an open mouth, e.g. 'jawOpen', 'mouthOpen', 'viseme_aa'.")]
        public string mouthBlendShape = "jawOpen";
        [Tooltip("Blendshape weight at full loudness (0-100 for most rigs).")]
        public float mouthMaxWeight = 80f;
        public float mouthSensitivity = 12f;
        public float mouthSmoothing = 18f;

        [Header("Face the player")]
        [Tooltip("Usually the XR camera. Empty = Camera.main.")]
        public Transform player;
        public float turnSpeed = 4f;

        AudioSource _audio;
        int _mouthIndex = -1;
        float _mouthWeight;
        readonly float[] _samples = new float[256];

        void Awake()
        {
            _audio = GetComponent<AudioSource>();
            _audio.playOnAwake = false;
            if (faceMesh && !string.IsNullOrEmpty(mouthBlendShape))
            {
                _mouthIndex = faceMesh.sharedMesh.GetBlendShapeIndex(mouthBlendShape);
                if (_mouthIndex < 0)
                    Debug.LogWarning($"[CoachAvatar] Blendshape '{mouthBlendShape}' not found on {faceMesh.name}; lip flap disabled.");
            }
            if (!player && Camera.main) player = Camera.main.transform;
        }

        void OnEnable() { if (client) client.OnEncouragement += Deliver; }
        void OnDisable() { if (client) client.OnEncouragement -= Deliver; }

        public void Deliver(Encouragement enc)
        {
            if (animator)
            {
                string trigger = TriggerFor(enc.Situation);
                if (!string.IsNullOrEmpty(trigger)) animator.SetTrigger(trigger);
            }

            _audio.Stop(); // a newer line interrupts the old one
            if (enc.Voice)
            {
                _audio.clip = enc.Voice;
                _audio.Play();
            }
        }

        void Update()
        {
            bool speaking = _audio.isPlaying;
            if (animator && !string.IsNullOrEmpty(talkingBool))
                animator.SetBool(talkingBool, speaking);

            UpdateMouth(speaking);
            FacePlayer();
        }

        void UpdateMouth(bool speaking)
        {
            if (_mouthIndex < 0) return;

            float target = 0f;
            if (speaking)
            {
                _audio.GetOutputData(_samples, 0);
                float sum = 0f;
                for (int i = 0; i < _samples.Length; i++) sum += _samples[i] * _samples[i];
                float rms = Mathf.Sqrt(sum / _samples.Length);
                target = Mathf.Clamp01(rms * mouthSensitivity) * mouthMaxWeight;
            }
            _mouthWeight = Mathf.Lerp(_mouthWeight, target, Time.deltaTime * mouthSmoothing);
            faceMesh.SetBlendShapeWeight(_mouthIndex, _mouthWeight);
        }

        void FacePlayer()
        {
            if (!player) return;
            Vector3 dir = player.position - transform.position;
            dir.y = 0f;
            if (dir.sqrMagnitude < 0.01f) return;
            transform.rotation = Quaternion.Slerp(transform.rotation,
                Quaternion.LookRotation(dir), Time.deltaTime * turnSpeed);
        }

        string TriggerFor(EncouragementSituation s)
        {
            switch (s)
            {
                case EncouragementSituation.Slowing: return slowingTrigger;
                case EncouragementSituation.Consistent: return consistentTrigger;
                case EncouragementSituation.FinalRep: return finalRepTrigger;
                case EncouragementSituation.SetComplete: return setCompleteTrigger;
                default: return null;
            }
        }
    }
}

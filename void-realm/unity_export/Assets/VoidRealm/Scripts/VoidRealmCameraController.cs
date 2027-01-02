using System;
using UnityEngine;

namespace VoidRealm
{
    /// <summary>
    /// Smooth orbit / pan / zoom / WASD fly camera with keys 1-6 jumping
    /// between Void Realm cinematic presets and R returning to the Hero Shot.
    /// </summary>
    [RequireComponent(typeof(Camera))]
    public class VoidRealmCameraController : MonoBehaviour
    {
        [Serializable]
        public struct Preset
        {
            public string id;
            public string label;
            public Vector3 position;
            public Vector3 target;
            public float fov;
        }

        [Header("Presets (Keys 1-6)")]
        [SerializeField] private Preset[] presets = Array.Empty<Preset>();

        [Header("Motion Tuning")]
        public float transitionSharpness = 5.5f;
        public float orbitSpeed = 0.28f;
        public float panSpeed = 0.08f;
        public float zoomSpeed = 8.0f;
        public float flySpeed = 24.0f;
        public float boostMultiplier = 2.8f;

        private Camera _cam;
        private Vector3 _pivot = Vector3.zero;
        private float _yaw;
        private float _pitch;
        private float _distance = 60f;
        private bool _transitioning;
        private Vector3 _goalPos;
        private Vector3 _goalTarget;
        private float _goalFov = 44f;
        private Vector3 _lastMouse;

        public Preset[] Presets => presets;

        public void SetPresets(Preset[] newPresets)
        {
            presets = newPresets ?? Array.Empty<Preset>();
        }

        private void Awake()
        {
            _cam = GetComponent<Camera>();
            SyncOrbitFromTransform(Vector3.zero);
            if (presets != null && presets.Length > 0)
            {
                SyncOrbitFromTransform(presets[0].target);
            }
        }

        private void SyncOrbitFromTransform(Vector3 pivot)
        {
            _pivot = pivot;
            Vector3 offset = transform.position - _pivot;
            _distance = Mathf.Max(2f, offset.magnitude);
            Vector3 dir = offset / _distance;
            _pitch = Mathf.Asin(Mathf.Clamp(dir.y, -0.985f, 0.985f)) * Mathf.Rad2Deg;
            _yaw = Mathf.Atan2(dir.x, dir.z) * Mathf.Rad2Deg;
        }

        public void GoToPreset(int index)
        {
            if (presets == null || index < 0 || index >= presets.Length) return;
            _goalPos = presets[index].position;
            _goalTarget = presets[index].target;
            _goalFov = presets[index].fov > 1f ? presets[index].fov : 44f;
            _transitioning = true;
        }

        public void SnapToPreset(int index)
        {
            if (presets == null || index < 0 || index >= presets.Length) return;
            if (_cam == null) _cam = GetComponent<Camera>();
            transform.position = presets[index].position;
            transform.LookAt(presets[index].target, Vector3.up);
            _cam.fieldOfView = presets[index].fov > 1f ? presets[index].fov : 44f;
            _transitioning = false;
            SyncOrbitFromTransform(presets[index].target);
        }

        private void Update()
        {
            HandleInput();

            if (_transitioning)
            {
                float t = 1f - Mathf.Exp(-transitionSharpness * Time.unscaledDeltaTime);
                transform.position = Vector3.Lerp(transform.position, _goalPos, t);
                Vector3 currentPivot = Vector3.Lerp(_pivot, _goalTarget, t);
                transform.LookAt(currentPivot, Vector3.up);
                _cam.fieldOfView = Mathf.Lerp(_cam.fieldOfView, _goalFov, t);
                SyncOrbitFromTransform(currentPivot);

                if (Vector3.Distance(transform.position, _goalPos) < 0.08f
                    && Vector3.Distance(_pivot, _goalTarget) < 0.08f)
                {
                    transform.position = _goalPos;
                    transform.LookAt(_goalTarget, Vector3.up);
                    _cam.fieldOfView = _goalFov;
                    SyncOrbitFromTransform(_goalTarget);
                    _transitioning = false;
                }
            }
        }

        private void HandleInput()
        {
#if ENABLE_LEGACY_INPUT_MANAGER || !ENABLE_INPUT_SYSTEM
            if (Input.GetKeyDown(KeyCode.Alpha1)) GoToPreset(0);
            else if (Input.GetKeyDown(KeyCode.Alpha2)) GoToPreset(1);
            else if (Input.GetKeyDown(KeyCode.Alpha3)) GoToPreset(2);
            else if (Input.GetKeyDown(KeyCode.Alpha4)) GoToPreset(3);
            else if (Input.GetKeyDown(KeyCode.Alpha5)) GoToPreset(4);
            else if (Input.GetKeyDown(KeyCode.Alpha6)) GoToPreset(5);
            else if (Input.GetKeyDown(KeyCode.R)) GoToPreset(0);

            Vector3 mouse = Input.mousePosition;
            if (Input.GetMouseButtonDown(0) || Input.GetMouseButtonDown(1) || Input.GetMouseButtonDown(2))
            {
                _lastMouse = mouse;
            }

            Vector3 delta = mouse - _lastMouse;
            bool userMoved = false;

            if (Input.GetMouseButton(0))
            {
                _transitioning = false;
                _yaw += delta.x * orbitSpeed;
                _pitch = Mathf.Clamp(_pitch - delta.y * orbitSpeed, -84f, 84f);
                userMoved = true;
            }
            else if (Input.GetMouseButton(1) || Input.GetMouseButton(2))
            {
                _transitioning = false;
                float scale = panSpeed * Mathf.Max(0.4f, _distance * 0.025f);
                _pivot += (-transform.right * delta.x - transform.up * delta.y) * scale;
                userMoved = true;
            }

            float scroll = Input.mouseScrollDelta.y;
            if (Mathf.Abs(scroll) > 0.001f)
            {
                _transitioning = false;
                _distance = Mathf.Clamp(_distance - scroll * zoomSpeed * (0.25f + _distance * 0.015f), 4f, 280f);
                userMoved = true;
            }

            float speed = flySpeed * (Input.GetKey(KeyCode.LeftShift) || Input.GetKey(KeyCode.RightShift) ? boostMultiplier : 1f);
            Vector3 move = Vector3.zero;
            if (Input.GetKey(KeyCode.W)) move += transform.forward;
            if (Input.GetKey(KeyCode.S)) move -= transform.forward;
            if (Input.GetKey(KeyCode.D)) move += transform.right;
            if (Input.GetKey(KeyCode.A)) move -= transform.right;
            if (Input.GetKey(KeyCode.E)) move += Vector3.up;
            if (Input.GetKey(KeyCode.Q)) move -= Vector3.up;

            if (move.sqrMagnitude > 0.001f)
            {
                _transitioning = false;
                _pivot += move.normalized * (speed * Time.unscaledDeltaTime);
                userMoved = true;
            }

            if (userMoved)
            {
                Quaternion rot = Quaternion.Euler(-_pitch, _yaw, 0f);
                Vector3 back = rot * Vector3.forward;
                transform.position = _pivot + back * _distance;
                transform.LookAt(_pivot, Vector3.up);
            }

            _lastMouse = mouse;
#endif
        }
    }
}

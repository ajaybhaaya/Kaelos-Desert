using System;
using System.Collections.Generic;
using UnityEngine;

namespace VoidRealm
{
    /// <summary>
    /// Animates pulsing HDR emissive runes (BladeRune, AltarCrack, ChainRune, CastleWindow),
    /// scrolls EnergyStream UVs, and applies gentle vertical bobbing to floating accent groups.
    /// Clones materials at runtime so project assets are never dirtied during Play Mode.
    /// </summary>
    public class VoidRealmAtmosphere : MonoBehaviour
    {
        [Serializable]
        public struct BobTarget
        {
            public Transform target;
            public float amplitude;
            public float speed;
            public float phase;
            [HideInInspector] public Vector3 baseLocalPos;
        }

        [Header("Emissive Rune Pulse")]
        public Material[] pulsingMaterials = Array.Empty<Material>();
        public float pulseSpeed = 1.45f;
        [Range(0f, 0.7f)] public float pulseDepth = 0.24f;

        [Header("Energy Stream Scroll")]
        public Material energyStreamMaterial;
        public float streamScrollSpeed = 0.42f;

        [Header("Floating Bobbing")]
        public List<BobTarget> bobTargets = new List<BobTarget>();

        private readonly List<Material> _runtimeClones = new List<Material>();
        private readonly List<Color> _baseEmissions = new List<Color>();
        private Material _runtimeStreamMat;
        private static readonly int EmissionColorId = Shader.PropertyToID("_EmissionColor");
        private static readonly int ScrollSpeedId = Shader.PropertyToID("_ScrollSpeed");
        private static readonly int MainTexId = Shader.PropertyToID("_MainTex");

        public void AddBobTarget(Transform target, float amplitude, float speed, float phase)
        {
            if (target == null) return;
            bobTargets.Add(new BobTarget
            {
                target = target,
                amplitude = amplitude,
                speed = speed,
                phase = phase,
                baseLocalPos = target.localPosition
            });
        }

        private void Start()
        {
            for (int i = 0; i < bobTargets.Count; i++)
            {
                BobTarget b = bobTargets[i];
                if (b.target != null)
                {
                    b.baseLocalPos = b.target.localPosition;
                    bobTargets[i] = b;
                }
            }

            Dictionary<Material, Material> remap = new Dictionary<Material, Material>();

            if (pulsingMaterials != null)
            {
                foreach (Material src in pulsingMaterials)
                {
                    if (src == null || remap.ContainsKey(src)) continue;
                    Material clone = new Material(src) { name = src.name + "_Runtime" };
                    remap[src] = clone;
                    _runtimeClones.Add(clone);
                    _baseEmissions.Add(clone.HasProperty(EmissionColorId) ? clone.GetColor(EmissionColorId) : Color.black);
                }
            }

            if (energyStreamMaterial != null && !remap.ContainsKey(energyStreamMaterial))
            {
                _runtimeStreamMat = new Material(energyStreamMaterial) { name = energyStreamMaterial.name + "_Runtime" };
                remap[energyStreamMaterial] = _runtimeStreamMat;
                if (_runtimeStreamMat.HasProperty(ScrollSpeedId))
                {
                    _runtimeStreamMat.SetFloat(ScrollSpeedId, streamScrollSpeed);
                }
            }

            if (remap.Count > 0)
            {
                MeshRenderer[] renderers = GetComponentsInChildren<MeshRenderer>(true);
                foreach (MeshRenderer mr in renderers)
                {
                    Material[] mats = mr.sharedMaterials;
                    bool modified = false;
                    for (int i = 0; i < mats.Length; i++)
                    {
                        if (mats[i] != null && remap.TryGetValue(mats[i], out Material runtimeMat))
                        {
                            mats[i] = runtimeMat;
                            modified = true;
                        }
                    }
                    if (modified)
                    {
                        mr.sharedMaterials = mats;
                    }
                }
            }
        }

        private void Update()
        {
            float t = Time.time;

            for (int i = 0; i < _runtimeClones.Count; i++)
            {
                Material mat = _runtimeClones[i];
                if (mat == null || !mat.HasProperty(EmissionColorId)) continue;
                float wave = 1.0f + Mathf.Sin(t * pulseSpeed + i * 1.17f) * pulseDepth;
                float shimmer = 1.0f + Mathf.Sin(t * pulseSpeed * 2.31f + i * 0.73f) * (pulseDepth * 0.35f);
                mat.SetColor(EmissionColorId, _baseEmissions[i] * (wave * shimmer));
            }

            if (_runtimeStreamMat != null)
            {
                if (_runtimeStreamMat.HasProperty(MainTexId))
                {
                    _runtimeStreamMat.SetTextureOffset(MainTexId, new Vector2(0f, -t * streamScrollSpeed));
                }
                if (_runtimeStreamMat.HasProperty(ScrollSpeedId))
                {
                    _runtimeStreamMat.SetFloat(ScrollSpeedId, streamScrollSpeed);
                }
            }

            for (int i = 0; i < bobTargets.Count; i++)
            {
                BobTarget b = bobTargets[i];
                if (b.target == null) continue;
                float offsetY = Mathf.Sin(t * b.speed + b.phase) * b.amplitude;
                b.target.localPosition = b.baseLocalPos + new Vector3(0f, offsetY, 0f);
            }
        }

        private void OnDestroy()
        {
            foreach (Material m in _runtimeClones)
            {
                if (m != null) Destroy(m);
            }
            if (_runtimeStreamMat != null) Destroy(_runtimeStreamMat);
        }
    }
}

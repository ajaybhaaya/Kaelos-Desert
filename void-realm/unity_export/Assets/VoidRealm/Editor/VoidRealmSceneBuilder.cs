#if UNITY_EDITOR
using System;
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.SceneManagement;

namespace VoidRealm
{
    [Serializable]
    public class VoidRealmManifest
    {
        public int seed;
        public int totalVertices;
        public int totalTriangles;
        public string skyboxTex;
        public string mapTex;
        public MapBoundsDto mapBounds;
        public List<MaterialDto> materials = new List<MaterialDto>();
        public List<IslandDto> islands = new List<IslandDto>();
        public List<ChainDto> chains = new List<ChainDto>();
        public List<LightDto> lights = new List<LightDto>();
        public List<CameraDto> cameras = new List<CameraDto>();
        public List<EmitterDto> emitters = new List<EmitterDto>();
        public List<GroupDto> groups = new List<GroupDto>();
    }

    [Serializable]
    public class MapBoundsDto
    {
        public float centerX;
        public float centerZ;
        public float halfSpan;
    }

    [Serializable]
    public class MaterialDto
    {
        public int id;
        public string name;
        public float[] albedo;
        public float metallic;
        public float roughness;
        public float[] emissive;
        public float emissiveStrength;
        public float alpha;
        public bool transparent;
        public bool doubleSided;
        public string albedoTex;
        public string emissiveTex;
        public string normalTex;
    }

    [Serializable]
    public class IslandDto
    {
        public string id;
        public string label;
        public string kind;
        public Vector3 center;
        public float radius;
        public float height;
        public string propSummary;
        public Vector3 chainAnchor;
        public string chainKind;
        public float bobPhase;
        public float bobAmp;
    }

    [Serializable]
    public class ChainDto
    {
        public string id;
        public string fromIsland;
        public string toIsland;
        public Vector3 start;
        public Vector3 end;
        public float sag;
        public int linkCount;
        public string kind;
        public bool isBroken;
        public float brokenAt;
    }

    [Serializable]
    public class LightDto
    {
        public string name;
        public string kind;
        public Vector3 pos;
        public Vector3 dir;
        public float[] color;
        public float intensity;
        public float range;
    }

    [Serializable]
    public class CameraDto
    {
        public string id;
        public string label;
        public Vector3 pos;
        public Vector3 target;
        public float fovDeg;
    }

    [Serializable]
    public class EmitterDto
    {
        public string name;
        public Vector3 center;
        public Vector3 boxExtent;
        public float[] color;
        public int count;
        public bool isEmber;
    }

    [Serializable]
    public class GroupDto
    {
        public string name;
        public Vector3 min;
        public Vector3 max;
        public int vertices;
        public int triangles;
    }

    public static class VoidRealmSceneBuilder
    {
        private const string RootAssetDir = "Assets/VoidRealm";
        private const string ManifestPath = RootAssetDir + "/Data/scene_manifest.json";
        private const string TexturesDir = RootAssetDir + "/Textures";
        private const string ModelsDir = RootAssetDir + "/Models";
        private const string MaterialsDir = RootAssetDir + "/Materials";
        private const string ScenePath = RootAssetDir + "/VoidRealm.unity";

        private static readonly HashSet<string> ColliderGroups = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            "void_blade_island",
            "castle_island",
            "debris_islands"
        };

        private static readonly HashSet<string> NoShadowGroups = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            "energy_streams",
            "light_beams"
        };

        [MenuItem("Void Realm/Build Archipelago Scene")]
        public static void BuildArchipelagoScene()
        {
            VoidRealmManifest manifest = LoadManifest();
            if (manifest == null)
            {
                return;
            }

            Directory.CreateDirectory(MaterialsDir);
            AssetDatabase.Refresh();

            bool isUrp = IsUrpActive();
            Debug.Log($"[VoidRealm] Building archipelago scene (seed={manifest.seed}, tris={manifest.totalTriangles}, pipeline={(isUrp ? "URP" : "Built-in")})");

            ConfigureTextures();
            Dictionary<string, Material> materials = CreateOrUpdateMaterials(manifest, isUrp);
            Material skyboxMat = CreateOrUpdateSkybox(manifest);

            Scene scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            RenderSettings.skybox = skyboxMat;
            RenderSettings.fog = true;
            RenderSettings.fogMode = FogMode.ExponentialSquared;
            RenderSettings.fogColor = new Color(0.032f, 0.018f, 0.068f, 1.0f);
            RenderSettings.fogDensity = 0.0046f;
            RenderSettings.ambientMode = AmbientMode.Trilight;
            RenderSettings.ambientSkyColor = new Color(0.24f, 0.20f, 0.38f, 1.0f);
            RenderSettings.ambientEquatorColor = new Color(0.18f, 0.11f, 0.28f, 1.0f);
            RenderSettings.ambientGroundColor = new Color(0.06f, 0.04f, 0.11f, 1.0f);

            GameObject root = new GameObject("VoidRealm_Archipelago");
            VoidRealmAtmosphere atmosphere = root.AddComponent<VoidRealmAtmosphere>();

            InstantiateModels(root.transform, materials, atmosphere);
            CreateLights(root.transform, manifest);
            CreateParticles(root.transform, manifest, isUrp);
            CreateMainCamera(manifest);

            RegisterAtmosphereMaterials(atmosphere, materials);

            EditorSceneManager.MarkSceneDirty(scene);
            bool saved = EditorSceneManager.SaveScene(scene, ScenePath);
            AssetDatabase.SaveAssets();
            AssetDatabase.Refresh();

            if (saved)
            {
                Debug.Log($"[VoidRealm] Saved complete scene to {ScenePath}");
            }
            else
            {
                Debug.LogError($"[VoidRealm] Failed to save scene to {ScenePath}");
            }
        }

        [MenuItem("Void Realm/Reset Camera to Hero Shot")]
        public static void ResetCameraToHeroShot()
        {
            VoidRealmManifest manifest = LoadManifest();
            if (manifest == null || manifest.cameras == null || manifest.cameras.Count == 0)
            {
                return;
            }

            Camera cam = Camera.main;
            if (cam == null)
            {
                Debug.LogWarning("[VoidRealm] No MainCamera found in the active scene.");
                return;
            }

            CameraDto hero = manifest.cameras[0];
            Undo.RecordObject(cam.transform, "Reset Void Realm Camera");
            cam.transform.position = hero.pos;
            cam.transform.LookAt(hero.target, Vector3.up);
            cam.fieldOfView = hero.fovDeg > 1f ? hero.fovDeg : 44f;

            VoidRealmCameraController ctrl = cam.GetComponent<VoidRealmCameraController>();
            if (ctrl != null)
            {
                ctrl.SnapToPreset(0);
            }
        }

        private static VoidRealmManifest LoadManifest()
        {
            if (!File.Exists(ManifestPath))
            {
                Debug.LogError($"[VoidRealm] Manifest not found at {ManifestPath}. Copy unity_export/Assets/VoidRealm into Assets/.");
                return null;
            }
            string json = File.ReadAllText(ManifestPath);
            VoidRealmManifest manifest = JsonUtility.FromJson<VoidRealmManifest>(json);
            if (manifest == null)
            {
                Debug.LogError("[VoidRealm] Failed to deserialize scene_manifest.json.");
            }
            return manifest;
        }

        private static bool IsUrpActive()
        {
            RenderPipelineAsset rp = GraphicsSettings.currentRenderPipeline;
            if (rp == null) return false;
            return rp.GetType().Name.IndexOf("Universal", StringComparison.OrdinalIgnoreCase) >= 0
                && Shader.Find("Universal Render Pipeline/Lit") != null;
        }

        private static void ConfigureTextures()
        {
            string[] guids = AssetDatabase.FindAssets("t:Texture2D", new[] { TexturesDir });
            foreach (string guid in guids)
            {
                string path = AssetDatabase.GUIDToAssetPath(guid);
                TextureImporter importer = AssetImporter.GetAtPath(path) as TextureImporter;
                if (importer == null) continue;

                string file = Path.GetFileName(path).ToLowerInvariant();
                bool changed = false;

                if (file.Contains("normal"))
                {
                    if (importer.textureType != TextureImporterType.NormalMap)
                    {
                        importer.textureType = TextureImporterType.NormalMap;
                        changed = true;
                    }
                    if (importer.sRGBTexture)
                    {
                        importer.sRGBTexture = false;
                        changed = true;
                    }
                    if (importer.wrapMode != TextureWrapMode.Repeat)
                    {
                        importer.wrapMode = TextureWrapMode.Repeat;
                        changed = true;
                    }
                }
                else if (file.Contains("skybox"))
                {
                    if (!importer.sRGBTexture) { importer.sRGBTexture = true; changed = true; }
                    if (importer.wrapModeU != TextureWrapMode.Repeat) { importer.wrapModeU = TextureWrapMode.Repeat; changed = true; }
                    if (importer.wrapModeV != TextureWrapMode.Clamp) { importer.wrapModeV = TextureWrapMode.Clamp; changed = true; }
                    if (importer.maxTextureSize < 4096) { importer.maxTextureSize = 4096; changed = true; }
                    if (importer.mipmapEnabled) { importer.mipmapEnabled = false; changed = true; }
                }
                else
                {
                    if (!importer.sRGBTexture) { importer.sRGBTexture = true; changed = true; }
                    TextureWrapMode desiredWrap = file.Contains("altar") || file.Contains("window") || file.Contains("blade_rune") || file.Contains("map")
                        ? TextureWrapMode.Clamp
                        : TextureWrapMode.Repeat;
                    if (importer.wrapMode != desiredWrap)
                    {
                        importer.wrapMode = desiredWrap;
                        changed = true;
                    }
                    if (!importer.mipmapEnabled)
                    {
                        importer.mipmapEnabled = true;
                        changed = true;
                    }
                }

                if (changed)
                {
                    importer.SaveAndReimport();
                }
            }
        }

        private static Texture2D LoadTex(string filename)
        {
            if (string.IsNullOrEmpty(filename)) return null;
            return AssetDatabase.LoadAssetAtPath<Texture2D>(TexturesDir + "/" + filename);
        }

        private static Color ArrToColor(float[] c, float a = 1f)
        {
            if (c == null || c.Length < 3) return new Color(1f, 1f, 1f, a);
            return new Color(c[0], c[1], c[2], a);
        }

        private static Dictionary<string, Material> CreateOrUpdateMaterials(VoidRealmManifest manifest, bool isUrp)
        {
            Dictionary<string, Material> map = new Dictionary<string, Material>(StringComparer.OrdinalIgnoreCase);
            Shader litShader = isUrp
                ? Shader.Find("Universal Render Pipeline/Lit")
                : Shader.Find("Standard");
            if (litShader == null)
            {
                litShader = Shader.Find("Standard");
            }
            Shader energyShader = Shader.Find("VoidRealm/EnergyStream");

            foreach (MaterialDto dto in manifest.materials)
            {
                string matPath = $"{MaterialsDir}/{dto.name}.mat";
                Material mat = AssetDatabase.LoadAssetAtPath<Material>(matPath);
                bool useEnergyShader = dto.name.Equals("EnergyStream", StringComparison.OrdinalIgnoreCase) && energyShader != null;
                Shader targetShader = useEnergyShader ? energyShader : litShader;

                if (mat == null)
                {
                    mat = new Material(targetShader) { name = dto.name };
                    AssetDatabase.CreateAsset(mat, matPath);
                }
                else
                {
                    mat.shader = targetShader;
                }

                Color baseCol = ArrToColor(dto.albedo, dto.alpha);
                Color emCol = ArrToColor(dto.emissive, 1f) * Mathf.Max(0f, dto.emissiveStrength);
                Texture2D albedoTex = LoadTex(dto.albedoTex);
                Texture2D emissiveTex = LoadTex(dto.emissiveTex);
                Texture2D normalTex = LoadTex(dto.normalTex);

                if (useEnergyShader)
                {
                    mat.SetColor("_Color", baseCol);
                    mat.SetColor("_EmissionColor", emCol);
                    mat.SetFloat("_Intensity", Mathf.Max(0.8f, dto.emissiveStrength * 0.75f));
                    mat.renderQueue = (int)RenderQueue.Transparent;
                }
                else
                {
                    if (isUrp)
                    {
                        mat.SetColor("_BaseColor", baseCol);
                        if (albedoTex != null) mat.SetTexture("_BaseMap", albedoTex);
                        mat.SetFloat("_Metallic", dto.metallic);
                        mat.SetFloat("_Smoothness", 1f - dto.roughness);
                        mat.SetFloat("_Cull", dto.doubleSided ? (float)CullMode.Off : (float)CullMode.Back);

                        if (dto.transparent)
                        {
                            mat.SetFloat("_Surface", 1f);
                            mat.SetFloat("_Blend", 0f);
                            mat.SetFloat("_SrcBlend", (float)BlendMode.SrcAlpha);
                            mat.SetFloat("_DstBlend", (float)BlendMode.OneMinusSrcAlpha);
                            mat.SetFloat("_ZWrite", 0f);
                            mat.EnableKeyword("_SURFACE_TYPE_TRANSPARENT");
                            mat.SetOverrideTag("RenderType", "Transparent");
                            mat.renderQueue = (int)RenderQueue.Transparent;
                        }
                        else
                        {
                            mat.SetFloat("_Surface", 0f);
                            mat.SetFloat("_ZWrite", 1f);
                            mat.DisableKeyword("_SURFACE_TYPE_TRANSPARENT");
                            mat.SetOverrideTag("RenderType", "Opaque");
                            mat.renderQueue = -1;
                        }
                    }
                    else
                    {
                        mat.SetColor("_Color", baseCol);
                        if (albedoTex != null) mat.SetTexture("_MainTex", albedoTex);
                        mat.SetFloat("_Metallic", dto.metallic);
                        mat.SetFloat("_Glossiness", 1f - dto.roughness);
                        mat.SetFloat("_Cull", dto.doubleSided ? (float)CullMode.Off : (float)CullMode.Back);

                        if (dto.transparent)
                        {
                            mat.SetFloat("_Mode", 2f); // Fade (SrcAlpha / OneMinusSrcAlpha)
                            mat.SetInt("_SrcBlend", (int)BlendMode.SrcAlpha);
                            mat.SetInt("_DstBlend", (int)BlendMode.OneMinusSrcAlpha);
                            mat.SetInt("_ZWrite", 0);
                            mat.DisableKeyword("_ALPHATEST_ON");
                            mat.EnableKeyword("_ALPHABLEND_ON");
                            mat.DisableKeyword("_ALPHAPREMULTIPLY_ON");
                            mat.SetOverrideTag("RenderType", "Transparent");
                            mat.renderQueue = (int)RenderQueue.Transparent;
                        }
                        else
                        {
                            mat.SetFloat("_Mode", 0f);
                            mat.SetInt("_SrcBlend", (int)BlendMode.One);
                            mat.SetInt("_DstBlend", (int)BlendMode.Zero);
                            mat.SetInt("_ZWrite", 1);
                            mat.DisableKeyword("_ALPHATEST_ON");
                            mat.DisableKeyword("_ALPHABLEND_ON");
                            mat.DisableKeyword("_ALPHAPREMULTIPLY_ON");
                            mat.SetOverrideTag("RenderType", "Opaque");
                            mat.renderQueue = -1;
                        }
                    }

                    if (normalTex != null)
                    {
                        mat.SetTexture("_BumpMap", normalTex);
                        float bumpScale = dto.name.Equals("ChainIron", StringComparison.OrdinalIgnoreCase) ? 1.25f : 1.0f;
                        mat.SetFloat("_BumpScale", bumpScale);
                        mat.EnableKeyword("_NORMALMAP");
                    }

                    if (dto.emissiveStrength > 0.001f || emissiveTex != null)
                    {
                        mat.EnableKeyword("_EMISSION");
                        mat.globalIlluminationFlags = MaterialGlobalIlluminationFlags.RealtimeEmissive;
                        mat.SetColor("_EmissionColor", emCol);
                        if (emissiveTex != null) mat.SetTexture("_EmissionMap", emissiveTex);
                    }
                    else
                    {
                        mat.DisableKeyword("_EMISSION");
                        mat.SetColor("_EmissionColor", Color.black);
                    }
                }

                EditorUtility.SetDirty(mat);
                map[dto.name] = mat;
            }

            return map;
        }

        private static Material CreateOrUpdateSkybox(VoidRealmManifest manifest)
        {
            string skyPath = MaterialsDir + "/VoidRealmSkybox.mat";
            Shader panoShader = Shader.Find("Skybox/Panoramic");
            Material sky = AssetDatabase.LoadAssetAtPath<Material>(skyPath);
            if (sky == null)
            {
                sky = new Material(panoShader != null ? panoShader : Shader.Find("Skybox/Procedural"))
                {
                    name = "VoidRealmSkybox"
                };
                AssetDatabase.CreateAsset(sky, skyPath);
            }
            else if (panoShader != null)
            {
                sky.shader = panoShader;
            }

            string texName = string.IsNullOrEmpty(manifest.skyboxTex) ? "void_realm_skybox.png" : manifest.skyboxTex;
            Texture2D skyTex = LoadTex(texName);
            if (skyTex != null)
            {
                sky.SetTexture("_MainTex", skyTex);
            }
            if (sky.HasProperty("_Mapping")) sky.SetFloat("_Mapping", 1f);
            if (sky.HasProperty("_ImageType")) sky.SetFloat("_ImageType", 0f);
            if (sky.HasProperty("_Exposure")) sky.SetFloat("_Exposure", 1.15f);
            if (sky.HasProperty("_Tint")) sky.SetColor("_Tint", new Color(0.58f, 0.56f, 0.66f, 1f));
            if (sky.HasProperty("_Rotation")) sky.SetFloat("_Rotation", 0f);

            EditorUtility.SetDirty(sky);
            return sky;
        }

        private static Material MatchMaterial(string rawName, Dictionary<string, Material> materials)
        {
            if (string.IsNullOrEmpty(rawName)) return null;
            string cleaned = rawName.Replace(" (Instance)", "").Trim();
            if (materials.TryGetValue(cleaned, out Material exact)) return exact;

            if (cleaned.EndsWith("Mat", StringComparison.OrdinalIgnoreCase))
            {
                string trimmed = cleaned.Substring(0, cleaned.Length - 3);
                if (materials.TryGetValue(trimmed, out Material trimmedMat)) return trimmedMat;
            }

            foreach (KeyValuePair<string, Material> kv in materials)
            {
                if (cleaned.IndexOf(kv.Key, StringComparison.OrdinalIgnoreCase) >= 0)
                {
                    return kv.Value;
                }
            }
            return null;
        }

        private static void InstantiateModels(
            Transform parent,
            Dictionary<string, Material> materials,
            VoidRealmAtmosphere atmosphere)
        {
            if (!Directory.Exists(ModelsDir))
            {
                Debug.LogError($"[VoidRealm] Models directory missing: {ModelsDir}");
                return;
            }

            string[] objPaths = Directory.GetFiles(ModelsDir, "*.obj");
            Array.Sort(objPaths, StringComparer.OrdinalIgnoreCase);

            foreach (string fsPath in objPaths)
            {
                string assetPath = fsPath.Replace("\\", "/");
                GameObject prefab = AssetDatabase.LoadAssetAtPath<GameObject>(assetPath);
                if (prefab == null)
                {
                    Debug.LogWarning($"[VoidRealm] Could not load OBJ prefab: {assetPath}");
                    continue;
                }

                string groupName = Path.GetFileNameWithoutExtension(assetPath);
                GameObject instance = (GameObject)PrefabUtility.InstantiatePrefab(prefab, parent);
                if (instance == null)
                {
                    instance = UnityEngine.Object.Instantiate(prefab, parent);
                }
                instance.name = groupName;
                instance.transform.localPosition = Vector3.zero;
                instance.transform.localRotation = Quaternion.identity;
                instance.transform.localScale = Vector3.one;

                bool addColliders = ColliderGroups.Contains(groupName);
                bool disableShadows = NoShadowGroups.Contains(groupName);

                MeshRenderer[] renderers = instance.GetComponentsInChildren<MeshRenderer>(true);
                foreach (MeshRenderer mr in renderers)
                {
                    Material[] slots = mr.sharedMaterials;
                    bool isTransparentGroup = disableShadows;
                    for (int i = 0; i < slots.Length; i++)
                    {
                        Material matched = slots[i] != null ? MatchMaterial(slots[i].name, materials) : null;
                        if (matched == null)
                        {
                            matched = MatchMaterial(mr.gameObject.name, materials);
                        }
                        if (matched != null)
                        {
                            slots[i] = matched;
                            if (matched.name.Equals("EnergyStream", StringComparison.OrdinalIgnoreCase)
                                || matched.name.Equals("LightBeam", StringComparison.OrdinalIgnoreCase))
                            {
                                isTransparentGroup = true;
                            }
                        }
                    }
                    mr.sharedMaterials = slots;

                    if (isTransparentGroup)
                    {
                        mr.shadowCastingMode = ShadowCastingMode.Off;
                        mr.receiveShadows = false;
                    }

                    if (addColliders && !isTransparentGroup)
                    {
                        MeshFilter mf = mr.GetComponent<MeshFilter>();
                        if (mf != null && mf.sharedMesh != null && mr.GetComponent<MeshCollider>() == null)
                        {
                            MeshCollider mc = mr.gameObject.AddComponent<MeshCollider>();
                            mc.sharedMesh = mf.sharedMesh;
                        }
                    }
                }

                if (groupName.Equals("debris_islands", StringComparison.OrdinalIgnoreCase))
                {
                    atmosphere.AddBobTarget(instance.transform, 0.35f, 0.22f, 0.0f);
                }
                else if (groupName.Equals("energy_streams", StringComparison.OrdinalIgnoreCase))
                {
                    atmosphere.AddBobTarget(instance.transform, 0.20f, 0.45f, 1.2f);
                }
            }
        }

        private static void CreateLights(Transform parent, VoidRealmManifest manifest)
        {
            GameObject group = new GameObject("VoidRealm_Lights");
            group.transform.SetParent(parent, false);

            foreach (LightDto dto in manifest.lights)
            {
                GameObject go = new GameObject(dto.name);
                go.transform.SetParent(group.transform, false);
                go.transform.position = dto.pos;

                Light lt = go.AddComponent<Light>();
                lt.color = ArrToColor(dto.color, 1f);
                lt.intensity = Mathf.Max(0.05f, dto.intensity);

                if (string.Equals(dto.kind, "directional", StringComparison.OrdinalIgnoreCase))
                {
                    lt.type = LightType.Directional;
                    Vector3 forward = dto.dir.sqrMagnitude > 1e-6f ? dto.dir.normalized : Vector3.down;
                    go.transform.rotation = Quaternion.LookRotation(forward, Vector3.up);
                    bool isHeroRim = dto.name.IndexOf("Moon", StringComparison.OrdinalIgnoreCase) >= 0;
                    lt.shadows = isHeroRim ? LightShadows.Soft : LightShadows.None;
                }
                else
                {
                    lt.type = LightType.Point;
                    lt.range = dto.range > 0.5f ? dto.range : 28f;
                    lt.shadows = LightShadows.None;
                }
            }
        }

        private static void CreateParticles(Transform parent, VoidRealmManifest manifest, bool isUrp)
        {
            GameObject group = new GameObject("VoidRealm_Particles");
            group.transform.SetParent(parent, false);

            Shader pShader = isUrp
                ? Shader.Find("Universal Render Pipeline/Particles/Unlit")
                : Shader.Find("Particles/Standard Unlit");
            if (pShader == null)
            {
                pShader = Shader.Find("Legacy Shaders/Particles/Additive");
            }

            foreach (EmitterDto dto in manifest.emitters)
            {
                GameObject go = new GameObject(dto.name);
                go.transform.SetParent(group.transform, false);
                go.transform.position = dto.center;

                ParticleSystem ps = go.AddComponent<ParticleSystem>();
                ParticleSystem.MainModule main = ps.main;
                main.loop = true;
                main.prewarm = true;
                main.maxParticles = Mathf.Max(32, dto.count);
                main.simulationSpace = ParticleSystemSimulationSpace.World;
                main.startLifetime = dto.isEmber ? new ParticleSystem.MinMaxCurve(4f, 9f) : new ParticleSystem.MinMaxCurve(8f, 16f);
                main.startSpeed = dto.isEmber ? new ParticleSystem.MinMaxCurve(0.6f, 2.1f) : new ParticleSystem.MinMaxCurve(0.15f, 0.55f);
                main.startSize = dto.isEmber ? new ParticleSystem.MinMaxCurve(0.14f, 0.42f) : new ParticleSystem.MinMaxCurve(0.18f, 0.52f);
                Color pCol = ArrToColor(dto.color, dto.isEmber ? 0.9f : 0.42f);
                main.startColor = pCol;
                main.gravityModifier = dto.isEmber ? -0.025f : -0.004f;

                ParticleSystem.EmissionModule emission = ps.emission;
                emission.rateOverTime = Mathf.Max(8f, dto.count / (dto.isEmber ? 5.5f : 11f));

                ParticleSystem.ShapeModule shape = ps.shape;
                shape.shapeType = ParticleSystemShapeType.Box;
                shape.scale = new Vector3(
                    Mathf.Max(0.5f, dto.boxExtent.x),
                    Mathf.Max(0.5f, dto.boxExtent.y),
                    Mathf.Max(0.5f, dto.boxExtent.z)
                );

                ParticleSystem.VelocityOverLifetimeModule vel = ps.velocityOverLifetime;
                vel.enabled = true;
                vel.y = new ParticleSystem.MinMaxCurve(dto.isEmber ? 0.4f : 0.05f, dto.isEmber ? 1.8f : 0.25f);
                vel.x = new ParticleSystem.MinMaxCurve(-0.35f, 0.35f);
                vel.z = new ParticleSystem.MinMaxCurve(-0.35f, 0.35f);

                ParticleSystem.ColorOverLifetimeModule colLife = ps.colorOverLifetime;
                colLife.enabled = true;
                Gradient grad = new Gradient();
                grad.SetKeys(
                    new[] { new GradientColorKey(pCol, 0f), new GradientColorKey(pCol, 1f) },
                    new[]
                    {
                        new GradientAlphaKey(0f, 0f),
                        new GradientAlphaKey(dto.isEmber ? 0.95f : 0.45f, 0.2f),
                        new GradientAlphaKey(dto.isEmber ? 0.7f : 0.3f, 0.75f),
                        new GradientAlphaKey(0f, 1f)
                    }
                );
                colLife.color = grad;

                ParticleSystemRenderer psr = go.GetComponent<ParticleSystemRenderer>();
                psr.shadowCastingMode = ShadowCastingMode.Off;
                psr.receiveShadows = false;
                if (pShader != null)
                {
                    Material pMat = new Material(pShader) { name = dto.name + "_Mat" };
                    Color matCol = pCol;
                    pMat.SetColor(pMat.HasProperty("_BaseColor") ? "_BaseColor" : "_Color", matCol);
                    Texture2D softDot = AssetDatabase.GetBuiltinExtraResource<Texture2D>("Default-Particle.psd");
                    if (softDot != null)
                    {
                        if (pMat.HasProperty("_BaseMap")) pMat.SetTexture("_BaseMap", softDot);
                        if (pMat.HasProperty("_MainTex")) pMat.SetTexture("_MainTex", softDot);
                    }
                    if (pMat.HasProperty("_Surface")) pMat.SetFloat("_Surface", 1f);
                    if (pMat.HasProperty("_Blend")) pMat.SetFloat("_Blend", 2f);
                    if (pMat.HasProperty("_Mode")) pMat.SetFloat("_Mode", 4f);
                    if (pMat.HasProperty("_SrcBlend")) pMat.SetInt("_SrcBlend", (int)BlendMode.SrcAlpha);
                    if (pMat.HasProperty("_DstBlend")) pMat.SetInt("_DstBlend", (int)BlendMode.One);
                    if (pMat.HasProperty("_ZWrite")) pMat.SetInt("_ZWrite", 0);
                    pMat.renderQueue = (int)RenderQueue.Transparent;
                    string pMatPath = $"{MaterialsDir}/{dto.name}_Particle.mat";
                    Material existing = AssetDatabase.LoadAssetAtPath<Material>(pMatPath);
                    if (existing == null)
                    {
                        AssetDatabase.CreateAsset(pMat, pMatPath);
                        psr.sharedMaterial = pMat;
                    }
                    else
                    {
                        psr.sharedMaterial = existing;
                    }
                }
            }
        }

        private static void CreateMainCamera(VoidRealmManifest manifest)
        {
            GameObject camGo = new GameObject("Main Camera");
            camGo.tag = "MainCamera";
            Camera cam = camGo.AddComponent<Camera>();
            cam.nearClipPlane = 0.5f;
            cam.farClipPlane = 1600f;
            cam.allowHDR = true;
            cam.clearFlags = CameraClearFlags.Skybox;
            camGo.AddComponent<AudioListener>();

            VoidRealmCameraController ctrl = camGo.AddComponent<VoidRealmCameraController>();
            List<VoidRealmCameraController.Preset> presets = new List<VoidRealmCameraController.Preset>();
            foreach (CameraDto dto in manifest.cameras)
            {
                presets.Add(new VoidRealmCameraController.Preset
                {
                    id = dto.id,
                    label = dto.label,
                    position = dto.pos,
                    target = dto.target,
                    fov = dto.fovDeg > 1f ? dto.fovDeg : 44f
                });
            }
            ctrl.SetPresets(presets.ToArray());

            if (presets.Count > 0)
            {
                camGo.transform.position = presets[0].position;
                camGo.transform.LookAt(presets[0].target, Vector3.up);
                cam.fieldOfView = presets[0].fov;
                ctrl.SnapToPreset(0);
            }
        }

        private static void RegisterAtmosphereMaterials(
            VoidRealmAtmosphere atmosphere,
            Dictionary<string, Material> materials)
        {
            string[] pulseNames = { "BladeRune", "AltarCrack", "ChainRune", "CastleWindow" };
            List<Material> pulseMats = new List<Material>();
            foreach (string name in pulseNames)
            {
                if (materials.TryGetValue(name, out Material mat))
                {
                    pulseMats.Add(mat);
                }
            }
            atmosphere.pulsingMaterials = pulseMats.ToArray();

            if (materials.TryGetValue("EnergyStream", out Material streamMat))
            {
                atmosphere.energyStreamMaterial = streamMat;
            }
        }
    }
}
#endif

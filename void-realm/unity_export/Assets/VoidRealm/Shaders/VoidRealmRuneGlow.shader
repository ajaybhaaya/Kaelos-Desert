Shader "VoidRealm/RuneGlow"
{
    Properties
    {
        _Color ("Base Color", Color) = (0.14, 0.08, 0.22, 1.0)
        _EmissionMap ("Rune Emission Map", 2D) = "white" {}
        _EmissionColor ("HDR Rune Color", Color) = (0.90, 0.38, 1.0, 1.0)
        _RimColor ("Fresnel Rim Color", Color) = (0.72, 0.45, 1.0, 1.0)
        _RimPower ("Fresnel Power", Range(0.5, 8.0)) = 2.6
        _PulseSpeed ("Pulse Speed", Float) = 1.6
        _PulseAmount ("Pulse Amount", Range(0.0, 0.7)) = 0.25
        _Intensity ("Glow Intensity", Range(0.2, 8.0)) = 3.2
    }

    SubShader
    {
        Tags { "Queue"="Geometry" "RenderType"="Opaque" }
        Cull Off

        Pass
        {
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_fog
            #include "UnityCG.cginc"

            fixed4 _Color;
            sampler2D _EmissionMap;
            float4 _EmissionMap_ST;
            half4 _EmissionColor;
            half4 _RimColor;
            half _RimPower;
            float _PulseSpeed;
            half _PulseAmount;
            half _Intensity;

            struct appdata
            {
                float4 vertex : POSITION;
                float3 normal : NORMAL;
                float2 uv : TEXCOORD0;
                fixed4 color : COLOR;
            };

            struct v2f
            {
                float4 pos : SV_POSITION;
                float2 uv : TEXCOORD0;
                float3 worldNormal : TEXCOORD1;
                float3 worldPos : TEXCOORD2;
                fixed4 color : COLOR;
                UNITY_FOG_COORDS(3)
            };

            v2f vert(appdata v)
            {
                v2f o;
                o.pos = UnityObjectToClipPos(v.vertex);
                o.uv = TRANSFORM_TEX(v.uv, _EmissionMap);
                o.worldPos = mul(unity_ObjectToWorld, v.vertex).xyz;
                o.worldNormal = UnityObjectToWorldNormal(v.normal);
                o.color = v.color;
                UNITY_TRANSFER_FOG(o, o.pos);
                return o;
            }

            fixed4 frag(v2f i) : SV_Target
            {
                float3 n = normalize(i.worldNormal);
                float3 v = normalize(UnityWorldSpaceViewDir(i.worldPos));
                float fresnel = pow(saturate(1.0 - abs(dot(n, v))), _RimPower);

                float pulse = 1.0 + sin(_Time.y * _PulseSpeed + i.worldPos.y * 0.18) * _PulseAmount;
                half3 runeSample = tex2D(_EmissionMap, i.uv).rgb;
                half3 emissive = runeSample * _EmissionColor.rgb * (_Intensity * pulse);
                half3 rim = _RimColor.rgb * (fresnel * 1.45 * pulse);

                half3 rgb = _Color.rgb * i.color.rgb + emissive + rim;
                fixed4 col = fixed4(rgb, 1.0);
                UNITY_APPLY_FOG(i.fogCoord, col);
                return col;
            }
            ENDCG
        }
    }
    FallBack "Unlit/Color"
}

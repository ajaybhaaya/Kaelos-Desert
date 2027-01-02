Shader "VoidRealm/EnergyStream"
{
    Properties
    {
        _Color ("Base Tint", Color) = (0.76, 0.34, 1.0, 0.55)
        _EmissionColor ("HDR Glow Color", Color) = (0.85, 0.36, 1.0, 1.0)
        _Intensity ("Glow Intensity", Range(0.2, 6.0)) = 2.4
        _ScrollSpeed ("Scroll Speed", Float) = 0.42
        _StreakFreq ("Streak Frequency", Float) = 5.0
    }

    SubShader
    {
        Tags { "Queue"="Transparent" "RenderType"="Transparent" "IgnoreProjector"="True" }
        Blend SrcAlpha One
        ZWrite Off
        Cull Off
        Lighting Off

        Pass
        {
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_fog
            #include "UnityCG.cginc"

            fixed4 _Color;
            half4 _EmissionColor;
            half _Intensity;
            float _ScrollSpeed;
            float _StreakFreq;

            struct appdata
            {
                float4 vertex : POSITION;
                float2 uv : TEXCOORD0;
                fixed4 color : COLOR;
            };

            struct v2f
            {
                float4 pos : SV_POSITION;
                float2 uv : TEXCOORD0;
                fixed4 color : COLOR;
                UNITY_FOG_COORDS(1)
            };

            v2f vert(appdata v)
            {
                v2f o;
                o.pos = UnityObjectToClipPos(v.vertex);
                o.uv = v.uv;
                o.color = v.color;
                UNITY_TRANSFER_FOG(o, o.pos);
                return o;
            }

            fixed4 frag(v2f i) : SV_Target
            {
                float t = _Time.y * _ScrollSpeed;
                float edgeX = sin(saturate(i.uv.x) * 3.14159265);
                edgeX = pow(max(edgeX, 0.0), 1.45);
                float endFade = smoothstep(0.0, 0.14, i.uv.y) * smoothstep(1.0, 0.65, i.uv.y);

                float waveA = 0.5 + 0.5 * sin((i.uv.y * _StreakFreq - t * 2.2) * 6.28318 + sin(i.uv.x * 9.0) * 1.4);
                float waveB = 0.5 + 0.5 * sin((i.uv.y * (_StreakFreq * 1.7) - t * 3.6 + 1.1) * 6.28318 - i.uv.x * 7.0);
                float energy = saturate(0.35 + 0.65 * (waveA * 0.65 + waveB * 0.55));

                float alpha = edgeX * endFade * energy * _Color.a * max(0.25, i.color.a);
                half3 rgb = lerp(_Color.rgb, _EmissionColor.rgb, energy) * _Intensity * alpha;

                fixed4 col = fixed4(rgb, alpha);
                UNITY_APPLY_FOG_COLOR(i.fogCoord, col, fixed4(0, 0, 0, 0));
                return col;
            }
            ENDCG
        }
    }
    FallBack "Sprites/Default"
}

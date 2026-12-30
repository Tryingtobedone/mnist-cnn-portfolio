"""Interactive neural activation visualization for MNIST Lab."""

from __future__ import annotations

import json

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import tensorflow as tf

MODEL_OPTIONS = {
    "Fully Connected Network": "fc",
    "Baseline CNN": "cnn",
    "Challenge CNN": "challenge",
}


def _extract_activations(model, tensor: np.ndarray) -> dict:
    """Extract actual activations using the existing trained model."""

    conv_layers = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.Conv2D)]
    flatten_layer = next(
        layer for layer in model.layers if isinstance(layer, tf.keras.layers.Flatten)
    )
    dense_layers = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.Dense)]

    if len(dense_layers) < 2:
        raise ValueError("Expected hidden Dense and output Dense layers.")

    hidden_layer = dense_layers[-2]
    output_layer = dense_layers[-1]

    # Build a fresh symbolic graph through the existing trained layers.
    symbolic_input = tf.keras.Input(shape=(28, 28, 1))
    x = symbolic_input

    conv_output = None
    flatten_output = None
    hidden_output = None

    for layer in model.layers:
        x = layer(x)

        if conv_layers and layer.name == conv_layers[-1].name:
            conv_output = x

        if layer.name == flatten_layer.name:
            flatten_output = x

        if layer.name == hidden_layer.name:
            hidden_output = x

    outputs = [flatten_output, hidden_output]
    if conv_output is not None:
        outputs.insert(0, conv_output)

    probe = tf.keras.Model(symbolic_input, outputs)
    values = probe(
        tf.convert_to_tensor(tensor, dtype=tf.float32),
        training=False,
    )

    if not isinstance(values, (list, tuple)):
        values = [values]

    values = [np.asarray(value[0]) for value in values]

    if conv_output is not None:
        conv_activation, flat_activation, hidden_activation = values
    else:
        conv_activation = None
        flat_activation, hidden_activation = values

    W1, _ = hidden_layer.get_weights()
    W2, _ = output_layer.get_weights()

    probabilities = np.asarray(
        model(
            tf.convert_to_tensor(tensor, dtype=tf.float32),
            training=False,
        )
    )[0]

    predicted = int(np.argmax(probabilities))
    contribution = hidden_activation * W2[:, predicted]

    # Select representative hidden neurons with positive contribution.
    positive_hidden = np.where(contribution > 0)[0]
    if len(positive_hidden):
        selected_hidden = positive_hidden[np.argsort(contribution[positive_hidden])[-12:][::-1]]
    else:
        selected_hidden = np.argsort(np.abs(contribution))[-12:][::-1]

    # Select representative input features.
    input_strength = np.maximum(
        flat_activation[:, None] * W1[:, selected_hidden],
        0,
    ).sum(axis=1)

    selected_features = np.argsort(input_strength)[-14:][::-1]

    edges = []
    for i, feature_index in enumerate(selected_features):
        for j, hidden_index in enumerate(selected_hidden):
            value = float(flat_activation[feature_index] * W1[feature_index, hidden_index])
            if value > 0:
                edges.append({"a": i, "b": j, "v": value})

    edges.sort(key=lambda edge: edge["v"], reverse=True)

    output_edges = [
        {"a": j, "v": float(contribution[index])}
        for j, index in enumerate(selected_hidden)
        if contribution[index] > 0
    ]

    feature_maps = []
    filter_ids = []

    if conv_activation is not None:
        strength = conv_activation.mean(axis=(0, 1))
        filter_ids = np.argsort(strength)[-4:][::-1].tolist()
        feature_maps = [conv_activation[:, :, int(index)].tolist() for index in filter_ids]
    else:
        # FC has no convolution feature maps. Show the input image instead.
        feature_maps = [tensor[0, :, :, 0].tolist()]
        filter_ids = ["Input"]

    return {
        "features": [float(flat_activation[index]) for index in selected_features],
        "hidden": [float(hidden_activation[index]) for index in selected_hidden],
        "outputs": [float(value) for value in probabilities],
        "edges": edges[:30],
        "output_edges": output_edges,
        "maps": feature_maps,
        "filter_ids": filter_ids,
        "prediction": predicted,
        "confidence": float(probabilities[predicted]),
        "model_type": "cnn" if conv_activation is not None else "fc",
    }


def _render_visualization(data: dict) -> None:
    """Render a lightweight animated canvas with actual model data."""

    payload = json.dumps(data, separators=(",", ":"))

    html = r"""
    <div style="background:#05080d;color:#e5edf5;padding:14px;
    border-radius:12px;font-family:Arial,sans-serif;width:100%;
    box-sizing:border-box">

      <div style="display:flex;justify-content:space-between;
      align-items:center;gap:8px;flex-wrap:wrap">
        <div>
          <div style="font-size:18px;font-weight:bold">
            Neural Pathways
          </div>
          <div style="font-size:11px;color:#8292a5">
            Actual activations · Learned weights
          </div>
        </div>
        <div style="font-size:11px;color:#22d3ee">
          ● LIVE SIGNAL
        </div>
      </div>

      <div style="position:relative;width:100%;margin-top:12px">
        <canvas id="mnist-static" style="width:100%;display:block"></canvas>
        <canvas id="mnist-motion" style="
        position:absolute;inset:0;width:100%;height:100%;
        pointer-events:none"></canvas>
      </div>

      <div style="font-size:11px;color:#8292a5;margin-top:8px">
        Cyan pathways represent positive numerical contributions
        to the predicted class logit.
      </div>
    </div>

    <script>
    (() => {
      const d = __DATA__;
      const base = document.getElementById("mnist-static");
      const motion = document.getElementById("mnist-motion");
      const ctx = base.getContext("2d");
      const mctx = motion.getContext("2d");

      const W=1000,H=570;
      const ratio=Math.min(window.devicePixelRatio||1,1.5);

      [base,motion].forEach(c=>{
        c.width=W*ratio;
        c.height=H*ratio;
        c.getContext("2d").scale(ratio,ratio);
      });

      const fx=300,hx=650,ox=880;
      const fy=i=>260+(i-6.5)*25;
      const hy=i=>260+(i-5.5)*36;
      const oy=i=>65+i*48;

      function label(t,x,y,color="#9aabba",size=11,bold=false){
        ctx.fillStyle=color;
        ctx.font=(bold?"bold ":"")+size+"px Arial";
        ctx.textAlign="center";
        ctx.fillText(t,x,y);
      }

      function neuron(x,y,r,active){
        ctx.beginPath();
        ctx.arc(x,y,r,0,Math.PI*2);
        ctx.fillStyle=active?"#123b49":"#101923";
        ctx.fill();
        ctx.strokeStyle=active?"#22d3ee":"#40505f";
        ctx.lineWidth=1.3;
        ctx.stroke();
      }

      function drawMap(map,x,y,size){
        const n=map.length,cell=size/n;
        const max=Math.max(...map.flat(),0.0001);
        for(let r=0;r<n;r++){
          for(let c=0;c<n;c++){
            const v=Math.max(0,map[r][c]/max);
            ctx.fillStyle=`hsl(${260-v*225},90%,${7+v*55}%)`;
            ctx.fillRect(x+c*cell,y+r*cell,cell+0.5,cell+0.5);
          }
        }
      }

      // Static layer
      label("FEATURE MAPS / INPUT",100,25,"#22d3ee",12,true);
      label("FEATURES",300,25,"#22d3ee",12,true);
      label("DENSE",650,25,"#22d3ee",12,true);
      label("OUTPUT",880,25,"#22d3ee",12,true);

      d.maps.forEach((map,i)=>{
        const y=55+i*112;
        drawMap(map,45,y,82);
        label("Filter "+d.filter_ids[i],86,y+94);
      });

      d.edges.forEach(e=>{
        ctx.beginPath();
        ctx.moveTo(fx,fy(e.a));
        ctx.lineTo(hx,hy(e.b));
        ctx.strokeStyle="rgba(34,211,238,0.22)";
        ctx.lineWidth=0.8;
        ctx.stroke();
      });

      d.output_edges.forEach(e=>{
        ctx.beginPath();
        ctx.moveTo(hx,hy(e.a));
        ctx.lineTo(ox,oy(d.prediction));
        ctx.strokeStyle="rgba(34,211,238,0.28)";
        ctx.lineWidth=0.9;
        ctx.stroke();
      });

      d.features.forEach((v,i)=>neuron(fx,fy(i),5,true));
      d.hidden.forEach((v,i)=>neuron(hx,hy(i),7,true));

      label("⋮",fx,fy(13)+27,"#728397",20);
      label("⋮",hx,hy(11)+27,"#728397",20);

      d.outputs.forEach((v,i)=>{
        const active=i===d.prediction;
        neuron(ox,oy(i),active?15:10,active);

        ctx.textAlign="right";
        ctx.fillStyle=active?"#67e8f9":"#9aabba";
        ctx.font=active?"bold 13px Arial":"11px Arial";
        ctx.fillText(String(i),ox-23,oy(i)+4);

        ctx.textAlign="left";
        ctx.fillText((v*100).toFixed(3)+"%",ox+22,oy(i)+4);
      });

      label("PREDICTED: "+d.prediction,150,535,"#67e8f9",16,true);
      label("Confidence: "+(d.confidence*100).toFixed(4)+"%",
            150,555,"#9aabba",11);

      // Animated layer: light segments stay on their connection lines.
      const paths=[];

      d.edges.slice(0,20).forEach((e,i)=>{
        paths.push({
          x1:fx,y1:fy(e.a),x2:hx,y2:hy(e.b),
          delay:i*0.14,speed:0.27
        });
      });

      d.output_edges.forEach((e,i)=>{
        paths.push({
          x1:hx,y1:hy(e.a),x2:ox,y2:oy(d.prediction),
          delay:i*0.17,speed:0.29
        });
      });

      let start=null,last=0;
      function animate(now){
        if(start===null)start=now;
        if(now-last>=33){
          last=now;
          mctx.clearRect(0,0,W,H);
          const t=(now-start)/1000;

          paths.forEach(p=>{
            const head=(t*p.speed+p.delay)%1;
            const tail=Math.max(0,head-0.25);
            if(head<=0.005)return;

            const x1=p.x1+(p.x2-p.x1)*tail;
            const y1=p.y1+(p.y2-p.y1)*tail;
            const x2=p.x1+(p.x2-p.x1)*head;
            const y2=p.y1+(p.y2-p.y1)*head;

            mctx.save();
            const g=mctx.createLinearGradient(x1,y1,x2,y2);
            g.addColorStop(0,"rgba(34,211,238,0)");
            g.addColorStop(1,"rgba(207,250,254,1)");

            mctx.beginPath();
            mctx.moveTo(x1,y1);
            mctx.lineTo(x2,y2);
            mctx.strokeStyle=g;
            mctx.lineWidth=2.3;
            mctx.lineCap="round";
            mctx.shadowBlur=7;
            mctx.shadowColor="#22d3ee";
            mctx.stroke();
            mctx.restore();
          });
        }
        requestAnimationFrame(animate);
      }
      requestAnimationFrame(animate);
    })();
    </script>
    """

    components.html(
        html.replace("__DATA__", payload),
        height=640,
        scrolling=False,
    )


def render_neural_visualization(
    tensor: np.ndarray,
    prediction_service,
) -> None:
    """Display an interactive model selector and neural visualization."""

    st.subheader("Neural Network Visualization")
    st.caption(
        "Explore actual layer activations and learned connections for the image you just submitted."
    )

    selected_name = st.selectbox(
        "Choose model architecture",
        list(MODEL_OPTIONS),
        key="neural-visualization-model",
    )

    model_id = MODEL_OPTIONS[selected_name]

    try:
        with st.spinner(f"Extracting {selected_name} activations..."):
            model = prediction_service.registry.get_model(model_id)
            data = _extract_activations(model, tensor)

        st.markdown(
            f"**Prediction: {data['prediction']}** · Confidence: **{data['confidence']:.2%}**"
        )
        _render_visualization(data)

    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        st.error(f"Neural visualization could not be generated: {exc}")

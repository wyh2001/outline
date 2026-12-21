//! Traces the selected ONNX output backwards to determine whether to apply
//! sigmoid before resizing the matte. Sigmoid is applied when the output
//! comes from a `Conv` node.

use std::collections::{HashMap, HashSet};
#[cfg(any(feature = "backend-ort", feature = "backend-rten"))]
use std::fs::File;
#[cfg(any(feature = "backend-ort", feature = "backend-rten"))]
use std::path::Path;

use rten_onnx::onnx::{AttributeType, DataType};
use rten_onnx::protobuf::{
    DecodeMessage, Fields, OwnedValues, ProtobufError, ReadValue, ValueReader,
};

const MAX_CHAIN_DEPTH: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DetectedOutput {
    EmbeddedSigmoid,
    InferredLogits,
    Unknown,
}

/// Activation applied before matte resizing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum PostActivation {
    #[default]
    None,
    Sigmoid,
}

impl DetectedOutput {
    fn post_activation(self) -> PostActivation {
        match self {
            Self::EmbeddedSigmoid | Self::Unknown => PostActivation::None,
            Self::InferredLogits => PostActivation::Sigmoid,
        }
    }
}

/// Returns `PostActivation::None` if detection fails.
#[cfg(any(feature = "backend-ort", feature = "backend-rten"))]
pub(crate) fn detect_onnx_file_post_activation(
    path: &Path,
    selected_output_name: Option<&str>,
) -> PostActivation {
    detect_onnx_file_output(path, selected_output_name)
        .map(DetectedOutput::post_activation)
        .unwrap_or(PostActivation::None)
}

/// Returns `PostActivation::None` if detection fails.
#[cfg(any(test, all(target_arch = "wasm32", feature = "backend-ort-web")))]
pub(crate) fn detect_onnx_bytes_post_activation(
    bytes: &[u8],
    selected_output_name: Option<&str>,
) -> PostActivation {
    detect_onnx_bytes_output(bytes, selected_output_name)
        .map(DetectedOutput::post_activation)
        .unwrap_or(PostActivation::None)
}

#[cfg(any(feature = "backend-ort", feature = "backend-rten"))]
fn detect_onnx_file_output(
    path: &Path,
    selected_output_name: Option<&str>,
) -> Result<DetectedOutput, ProtobufError> {
    let file = File::open(path)?;
    let model = SlimModel::decode(ValueReader::from_file(file))?;
    Ok(classify_model(&model, selected_output_name))
}

#[cfg(any(test, all(target_arch = "wasm32", feature = "backend-ort-web")))]
fn detect_onnx_bytes_output(
    bytes: &[u8],
    selected_output_name: Option<&str>,
) -> Result<DetectedOutput, ProtobufError> {
    let model = SlimModel::decode(ValueReader::from_buf(bytes))?;
    Ok(classify_model(&model, selected_output_name))
}

fn classify_model(model: &SlimModel, selected_output_name: Option<&str>) -> DetectedOutput {
    let Some(graph) = &model.graph else {
        return DetectedOutput::Unknown;
    };

    let Some(mut current) = graph.select_output(selected_output_name) else {
        return DetectedOutput::Unknown;
    };

    let producers = graph.producers();
    let mut visited: HashSet<&str> = HashSet::new();

    for _ in 0..MAX_CHAIN_DEPTH {
        if !visited.insert(current) {
            return DetectedOutput::Unknown;
        }

        let Some(Some(node)) = producers.get(current) else {
            return DetectedOutput::Unknown;
        };

        if !node.is_standard_domain() {
            return DetectedOutput::Unknown;
        }

        let input = match node.op_type.as_str() {
            "Sigmoid" => return DetectedOutput::EmbeddedSigmoid,
            "Conv" => return DetectedOutput::InferredLogits,
            "Identity" | "Concat" => node.single_input(),
            "Cast" if node.cast_to.is_some_and(is_floating_cast_target) => node.single_input(),
            _ => return DetectedOutput::Unknown,
        };

        let Some(input) = input else {
            return DetectedOutput::Unknown;
        };
        current = input;
    }

    DetectedOutput::Unknown
}

impl SlimGraph {
    fn select_output(&self, name: Option<&str>) -> Option<&str> {
        let output = match name {
            Some(name) if !name.is_empty() => self.output_names.iter().find(|out| *out == name)?,
            _ => self.output_names.first()?,
        };
        (!output.is_empty()).then_some(output.as_str())
    }

    fn producers(&self) -> HashMap<&str, Option<&SlimNode>> {
        let mut producers: HashMap<&str, Option<&SlimNode>> =
            HashMap::with_capacity(self.nodes.len());
        for node in &self.nodes {
            for out in &node.outputs {
                if out.is_empty() {
                    continue;
                }
                producers
                    .entry(out.as_str())
                    .and_modify(|slot| *slot = None) // Mark duplicate producers as ambiguous.
                    .or_insert(Some(node));
            }
        }
        producers
    }
}

impl SlimNode {
    fn is_standard_domain(&self) -> bool {
        self.domain.is_empty() || self.domain == "ai.onnx"
    }

    fn single_input(&self) -> Option<&str> {
        match self.inputs.as_slice() {
            [input] if !input.is_empty() => Some(input),
            _ => None,
        }
    }
}

fn is_floating_cast_target(dt: DataType) -> bool {
    matches!(
        dt,
        DataType::FLOAT | DataType::FLOAT16 | DataType::DOUBLE | DataType::BFLOAT16
    )
}

#[derive(Default)]
struct SlimModel {
    graph: Option<SlimGraph>,
}

impl SlimModel {
    const GRAPH: u64 = 7;
}

impl DecodeMessage for SlimModel {
    type Types = OwnedValues;

    fn decode_fields<R: ReadValue<Types = Self::Types>>(
        mut fields: Fields<R>,
    ) -> Result<Self, ProtobufError> {
        let mut model = Self::default();
        while let Some(mut field) = fields.next()? {
            match field.number() {
                Self::GRAPH => model.graph = Some(SlimGraph::decode_field(&mut field)?),
                _ => field.skip()?,
            }
        }
        Ok(model)
    }
}

#[derive(Default)]
struct SlimGraph {
    nodes: Vec<SlimNode>,
    output_names: Vec<String>,
}

impl SlimGraph {
    const NODE: u64 = 1;
    const OUTPUT: u64 = 12;
}

impl DecodeMessage for SlimGraph {
    type Types = OwnedValues;

    fn decode_fields<R: ReadValue<Types = Self::Types>>(
        mut fields: Fields<R>,
    ) -> Result<Self, ProtobufError> {
        let mut graph = Self::default();
        while let Some(mut field) = fields.next()? {
            match field.number() {
                Self::NODE => graph.nodes.push(SlimNode::decode_field(&mut field)?),
                Self::OUTPUT => {
                    let info = SlimValueInfo::decode_field(&mut field)?;
                    graph.output_names.push(info.name);
                }
                _ => field.skip()?,
            }
        }
        Ok(graph)
    }
}

#[derive(Default)]
struct SlimValueInfo {
    name: String,
}

impl SlimValueInfo {
    const NAME: u64 = 1;
}

impl DecodeMessage for SlimValueInfo {
    type Types = OwnedValues;

    fn decode_fields<R: ReadValue<Types = Self::Types>>(
        mut fields: Fields<R>,
    ) -> Result<Self, ProtobufError> {
        let mut info = Self::default();
        while let Some(mut field) = fields.next()? {
            match field.number() {
                Self::NAME => info.name = field.read_string()?,
                _ => field.skip()?,
            }
        }
        Ok(info)
    }
}

#[derive(Default)]
struct SlimNode {
    inputs: Vec<String>,
    outputs: Vec<String>,
    op_type: String,
    domain: String,
    cast_to: Option<DataType>,
}

impl SlimNode {
    const INPUT: u64 = 1;
    const OUTPUT: u64 = 2;
    const OP_TYPE: u64 = 4;
    const ATTRIBUTE: u64 = 5;
    const DOMAIN: u64 = 7;
}

#[derive(Default)]
struct SlimIntAttribute {
    name: Option<String>,
    i: Option<i64>,
    attr_type: Option<AttributeType>,
}

impl SlimIntAttribute {
    const NAME: u64 = 1;
    const I: u64 = 3;
    const TYPE: u64 = 20;
}

impl DecodeMessage for SlimIntAttribute {
    type Types = OwnedValues;

    fn decode_fields<R: ReadValue<Types = Self::Types>>(
        mut fields: Fields<R>,
    ) -> Result<Self, ProtobufError> {
        let mut attr = Self::default();
        while let Some(mut field) = fields.next()? {
            match field.number() {
                Self::NAME => attr.name = Some(field.read_string()?),
                Self::I => attr.i = Some(field.get_int64()?),
                Self::TYPE => attr.attr_type = Some(AttributeType(field.get_enum()?)),
                // Skip tensor data and other unused fields.
                _ => field.skip()?,
            }
        }
        Ok(attr)
    }
}

impl DecodeMessage for SlimNode {
    type Types = OwnedValues;

    fn decode_fields<R: ReadValue<Types = Self::Types>>(
        mut fields: Fields<R>,
    ) -> Result<Self, ProtobufError> {
        let mut node = Self::default();
        let mut saw_op_type = false;

        while let Some(mut field) = fields.next()? {
            match field.number() {
                Self::INPUT => node.inputs.push(field.read_string()?),
                Self::OUTPUT => node.outputs.push(field.read_string()?),
                Self::OP_TYPE => {
                    node.op_type = field.read_string()?;
                    saw_op_type = true;
                }
                Self::ATTRIBUTE => {
                    // Decode attributes even if `op_type` hasn't appeared yet.
                    if saw_op_type && node.op_type != "Cast" {
                        field.skip()?;
                    } else {
                        let attr = SlimIntAttribute::decode_field(&mut field)?;
                        if attr.name.as_deref() == Some("to")
                            && matches!(attr.attr_type, None | Some(AttributeType::INT))
                        {
                            node.cast_to = attr.i.and_then(|v| i32::try_from(v).ok()).map(DataType);
                        }
                    }
                }
                Self::DOMAIN => node.domain = field.read_string()?,
                _ => field.skip()?,
            }
        }

        if node.op_type != "Cast" {
            node.cast_to = None;
        }
        Ok(node)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use rten_onnx::onnx::{
        AttributeProto, AttributeType, DataType, GraphProto, ModelProto, NodeProto, TensorProto,
        ValueInfoProto,
    };

    use super::*;

    fn node(op_type: &str, inputs: &[&str], outputs: &[&str]) -> NodeProto {
        NodeProto {
            op_type: Some(op_type.to_string()),
            input: inputs.iter().map(|s| (*s).to_string()).collect(),
            output: outputs.iter().map(|s| (*s).to_string()).collect(),
            ..Default::default()
        }
    }

    fn cast_node(input: &str, output: &str, to: Option<DataType>) -> NodeProto {
        let mut n = node("Cast", &[input], &[output]);
        if let Some(dt) = to {
            n.attribute.push(AttributeProto {
                name: Some("to".to_string()),
                i: Some(i64::from(dt.0)),
                r#type: Some(AttributeType::INT),
                ..Default::default()
            });
        }
        n
    }

    fn model_bytes(nodes: Vec<NodeProto>, outputs: &[&str]) -> Vec<u8> {
        let model = ModelProto {
            ir_version: Some(8),
            graph: Some(GraphProto {
                node: nodes,
                output: outputs
                    .iter()
                    .map(|name| ValueInfoProto {
                        name: Some((*name).to_string()),
                        ..Default::default()
                    })
                    .collect(),
                ..Default::default()
            }),
            ..Default::default()
        };
        model.write_buf().expect("fixture model should serialize")
    }

    #[test]
    fn detects_direct_sigmoid_and_conv_in_standard_domains() {
        for domain in [None, Some(""), Some("ai.onnx")] {
            let mut sig = node("Sigmoid", &["x"], &["y"]);
            sig.domain = domain.map(str::to_string);
            let bytes = model_bytes(vec![sig], &["y"]);
            assert_eq!(
                detect_onnx_bytes_output(&bytes, Some("y")).unwrap(),
                DetectedOutput::EmbeddedSigmoid
            );
            assert_eq!(
                detect_onnx_bytes_post_activation(&bytes, Some("y")),
                PostActivation::None
            );

            let mut conv = node("Conv", &["x", "w"], &["y"]);
            conv.domain = domain.map(str::to_string);
            let bytes = model_bytes(vec![conv], &["y"]);
            assert_eq!(
                detect_onnx_bytes_output(&bytes, Some("y")).unwrap(),
                DetectedOutput::InferredLogits
            );
            assert_eq!(
                detect_onnx_bytes_post_activation(&bytes, Some("y")),
                PostActivation::Sigmoid
            );
        }
    }

    #[test]
    fn traverses_identity_single_concat_and_floating_cast() {
        let bytes = model_bytes(
            vec![
                node("Conv", &["x", "w"], &["logits"]),
                node("Identity", &["logits"], &["id"]),
                node("Concat", &["id"], &["cat"]),
                cast_node("cat", "out", Some(DataType::FLOAT)),
            ],
            &["out"],
        );
        assert_eq!(
            detect_onnx_bytes_output(&bytes, Some("out")).unwrap(),
            DetectedOutput::InferredLogits
        );

        for dt in [
            DataType::FLOAT,
            DataType::FLOAT16,
            DataType::DOUBLE,
            DataType::BFLOAT16,
        ] {
            let bytes = model_bytes(
                vec![
                    node("Sigmoid", &["x"], &["prob"]),
                    cast_node("prob", "out", Some(dt)),
                ],
                &["out"],
            );
            assert_eq!(
                detect_onnx_bytes_output(&bytes, Some("out")).unwrap(),
                DetectedOutput::EmbeddedSigmoid
            );
        }
    }

    #[test]
    fn rejects_non_floating_or_missing_cast_and_multi_input_concat() {
        for dt in [
            None,
            Some(DataType::UINT8),
            Some(DataType::INT32),
            Some(DataType::BOOL),
            Some(DataType::FLOAT8E4M3FN),
        ] {
            let bytes = model_bytes(
                vec![
                    node("Sigmoid", &["x"], &["prob"]),
                    cast_node("prob", "out", dt),
                ],
                &["out"],
            );
            assert_eq!(
                detect_onnx_bytes_output(&bytes, Some("out")).unwrap(),
                DetectedOutput::Unknown
            );
        }

        let multi_concat = model_bytes(
            vec![
                node("Sigmoid", &["x"], &["a"]),
                node("Sigmoid", &["x"], &["b"]),
                node("Concat", &["a", "b"], &["out"]),
            ],
            &["out"],
        );
        assert_eq!(
            detect_onnx_bytes_output(&multi_concat, Some("out")).unwrap(),
            DetectedOutput::Unknown
        );
    }

    #[test]
    fn rejects_non_standard_domains_and_speculative_ops() {
        let mut custom_sig = node("Sigmoid", &["x"], &["out"]);
        custom_sig.domain = Some("com.custom".to_string());
        let bytes = model_bytes(vec![custom_sig], &["out"]);
        assert_eq!(
            detect_onnx_bytes_output(&bytes, Some("out")).unwrap(),
            DetectedOutput::Unknown
        );

        for op in [
            "Clip",
            "Add",
            "Gemm",
            "MatMul",
            "ConvTranspose",
            "Resize",
            "Reshape",
            "Constant",
        ] {
            let bytes = model_bytes(
                vec![node("Sigmoid", &["x"], &["s"]), node(op, &["s"], &["out"])],
                &["out"],
            );
            assert_eq!(
                detect_onnx_bytes_output(&bytes, Some("out")).unwrap(),
                DetectedOutput::Unknown,
                "operator {op} should not be traversed or classified"
            );
        }
    }

    #[test]
    fn selects_exact_output_in_multi_output_graph_and_ignores_unrelated_sigmoid() {
        let bytes = model_bytes(
            vec![
                node("Sigmoid", &["x"], &["internal_gate"]),
                node("Conv", &["internal_gate", "w"], &["primary_logits"]),
                node("Sigmoid", &["primary_logits"], &["aux_prob"]),
                node("Add", &["x", "y"], &["aux_feature"]),
            ],
            &["primary_logits", "aux_prob", "aux_feature"],
        );

        assert_eq!(
            detect_onnx_bytes_output(&bytes, Some("primary_logits")).unwrap(),
            DetectedOutput::InferredLogits
        );
        assert_eq!(
            detect_onnx_bytes_output(&bytes, Some("aux_prob")).unwrap(),
            DetectedOutput::EmbeddedSigmoid
        );
        assert_eq!(
            detect_onnx_bytes_output(&bytes, Some("aux_feature")).unwrap(),
            DetectedOutput::Unknown
        );
        assert_eq!(
            detect_onnx_bytes_output(&bytes, Some("internal_gate")).unwrap(),
            DetectedOutput::Unknown
        );
        assert_eq!(
            detect_onnx_bytes_output(&bytes, None).unwrap(),
            DetectedOutput::InferredLogits
        );
    }

    #[test]
    fn handles_ambiguous_producers_cycles_and_depth_limit() {
        let ambiguous = model_bytes(
            vec![
                node("Sigmoid", &["x"], &["out"]),
                node("Conv", &["x", "w"], &["out"]),
            ],
            &["out"],
        );
        assert_eq!(
            detect_onnx_bytes_output(&ambiguous, Some("out")).unwrap(),
            DetectedOutput::Unknown
        );

        let cycle = model_bytes(
            vec![
                node("Identity", &["b"], &["a"]),
                node("Identity", &["a"], &["b"]),
            ],
            &["a"],
        );
        assert_eq!(
            detect_onnx_bytes_output(&cycle, Some("a")).unwrap(),
            DetectedOutput::Unknown
        );

        let mut deep_nodes = vec![node("Sigmoid", &["x"], &["t0"])];
        for i in 0..=MAX_CHAIN_DEPTH {
            deep_nodes.push(node(
                "Identity",
                &[&format!("t{i}")],
                &[&format!("t{}", i + 1)],
            ));
        }
        let last = format!("t{}", MAX_CHAIN_DEPTH + 1);
        let deep = model_bytes(deep_nodes, &[&last]);
        assert_eq!(
            detect_onnx_bytes_output(&deep, Some(&last)).unwrap(),
            DetectedOutput::Unknown
        );
    }

    #[test]
    fn skips_initializers_and_constant_tensor_attributes() {
        let mut const_node = node("Constant", &[], &["c"]);
        const_node.attribute.push(AttributeProto {
            name: Some("value".to_string()),
            r#type: Some(AttributeType::TENSOR),
            t: Some(TensorProto {
                dims: vec![1024],
                data_type: Some(DataType::FLOAT),
                raw_data: Some(RefCell::new(vec![0u8; 4096])),
                ..Default::default()
            }),
            ..Default::default()
        });
        let model = ModelProto {
            ir_version: Some(8),
            graph: Some(GraphProto {
                node: vec![const_node, node("Conv", &["c", "w"], &["out"])],
                initializer: vec![TensorProto {
                    name: Some("w".to_string()),
                    dims: vec![1, 1, 1, 1],
                    data_type: Some(DataType::FLOAT),
                    raw_data: Some(RefCell::new(vec![0u8; 16_384])),
                    ..Default::default()
                }],
                output: vec![ValueInfoProto {
                    name: Some("out".to_string()),
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        };
        let bytes = model.write_buf().unwrap();
        assert_eq!(
            detect_onnx_bytes_output(&bytes, Some("out")).unwrap(),
            DetectedOutput::InferredLogits
        );
    }

    #[test]
    fn handles_cast_attribute_before_op_type() {
        fn varint(mut v: u64) -> Vec<u8> {
            let mut out = Vec::new();
            loop {
                let b = (v & 0x7f) as u8;
                v >>= 7;
                if v == 0 {
                    out.push(b);
                    break;
                }
                out.push(b | 0x80);
            }
            out
        }
        fn len_field(field: u64, payload: &[u8]) -> Vec<u8> {
            let mut out = varint((field << 3) | 2);
            out.extend(varint(payload.len() as u64));
            out.extend_from_slice(payload);
            out
        }

        let mut attr = Vec::new();
        attr.extend(len_field(1, b"to"));
        attr.extend(varint(3 << 3)); // field 3, wire type 0 (varint)
        attr.extend(varint(1)); // FLOAT

        let mut cast = Vec::new();
        cast.extend(len_field(1, b"logits"));
        cast.extend(len_field(2, b"out"));
        cast.extend(len_field(5, &attr)); // attribute before op_type
        cast.extend(len_field(4, b"Cast"));

        let mut conv = Vec::new();
        conv.extend(len_field(1, b"x"));
        conv.extend(len_field(2, b"logits"));
        conv.extend(len_field(4, b"Conv"));

        let mut graph = Vec::new();
        graph.extend(len_field(1, &conv));
        graph.extend(len_field(1, &cast));
        graph.extend(len_field(12, &len_field(1, b"out")));
        let model = len_field(7, &graph);

        assert_eq!(
            detect_onnx_bytes_output(&model, Some("out")).unwrap(),
            DetectedOutput::InferredLogits
        );
    }

    #[test]
    fn invalid_and_empty_inputs_fall_back_to_none() {
        assert_eq!(
            detect_onnx_bytes_post_activation(b"plain text", None),
            PostActivation::None
        );
        assert_eq!(
            detect_onnx_bytes_post_activation(&[], None),
            PostActivation::None
        );
        // Invalid wire type 6.
        assert!(detect_onnx_bytes_output(&[0x0e], None).is_err());
        assert_eq!(
            detect_onnx_bytes_post_activation(&[0x0e], None),
            PostActivation::None
        );
        // Truncated varint.
        assert!(detect_onnx_bytes_output(&[0x80], None).is_err());
        assert_eq!(
            detect_onnx_bytes_post_activation(&[0x80], None),
            PostActivation::None
        );
    }
}

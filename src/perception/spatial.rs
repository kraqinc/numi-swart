use super::observation::{
    BoundingBox, PerceptionResult, SpatialRelation, SpatialRelationKind,
};

const TOUCH_EPSILON: f32 = 0.001;
const NEAR_DISTANCE: f32 = 0.035;

/// Derives geometric relations only when both observations have valid boxes.
/// Semantically supplied relations are retained and are not duplicated.
pub(super) fn infer_missing_spatial_relations(
    result: &mut PerceptionResult,
    max_relations: usize,
) {
    if result.spatial_relations.len() >= max_relations {
        return;
    }

    for left_index in 0..result.observations.len() {
        for right_index in (left_index + 1)..result.observations.len() {
            if result.spatial_relations.len() >= max_relations {
                return;
            }

            let left = &result.observations[left_index];
            let right = &result.observations[right_index];
            let (Some(left_box), Some(right_box)) = (left.region, right.region) else {
                continue;
            };

            let Some((relation, from, to)) = relation_between(
                &left.id,
                left_box,
                &right.id,
                right_box,
            ) else {
                continue;
            };

            let exists = result.spatial_relations.iter().any(|existing| {
                (existing.from_observation == from && existing.to_observation == to)
                    || (existing.from_observation == to && existing.to_observation == from)
            });
            if exists {
                continue;
            }

            result.spatial_relations.push(SpatialRelation {
                from_observation: from.to_owned(),
                relation,
                to_observation: to.to_owned(),
                confidence: left.confidence.min(right.confidence),
            });
        }
    }
}

fn relation_between<'a>(
    left_id: &'a str,
    left: BoundingBox,
    right_id: &'a str,
    right: BoundingBox,
) -> Option<(SpatialRelationKind, &'a str, &'a str)> {
    if !left.is_valid() || !right.is_valid() {
        return None;
    }

    let left_right = left.x + left.width;
    let left_bottom = left.y + left.height;
    let right_right = right.x + right.width;
    let right_bottom = right.y + right.height;

    let left_contains = left.x <= right.x
        && left.y <= right.y
        && left_right >= right_right
        && left_bottom >= right_bottom;
    let right_contains = right.x <= left.x
        && right.y <= left.y
        && right_right >= left_right
        && right_bottom >= left_bottom;

    if left_contains && !right_contains {
        return Some((SpatialRelationKind::Contains, left_id, right_id));
    }
    if right_contains && !left_contains {
        return Some((SpatialRelationKind::Inside, left_id, right_id));
    }

    let overlap_x = left_right.min(right_right) - left.x.max(right.x);
    let overlap_y = left_bottom.min(right_bottom) - left.y.max(right.y);
    if overlap_x > 0.0 && overlap_y > 0.0 {
        return Some((SpatialRelationKind::Overlaps, left_id, right_id));
    }

    let gap_x = (right.x - left_right).max((left.x - right_right).max(0.0));
    let gap_y = (right.y - left_bottom).max((left.y - right_bottom).max(0.0));

    if gap_x <= TOUCH_EPSILON && gap_y <= TOUCH_EPSILON {
        return Some((SpatialRelationKind::Touching, left_id, right_id));
    }
    if gap_x.hypot(gap_y) <= NEAR_DISTANCE {
        return Some((SpatialRelationKind::Near, left_id, right_id));
    }

    if gap_x >= gap_y {
        if left.x < right.x {
            Some((SpatialRelationKind::LeftOf, left_id, right_id))
        } else {
            Some((SpatialRelationKind::RightOf, left_id, right_id))
        }
    } else if left.y < right.y {
        Some((SpatialRelationKind::Above, left_id, right_id))
    } else {
        Some((SpatialRelationKind::Below, left_id, right_id))
    }
}

#[cfg(test)]
mod tests {
    use super::infer_missing_spatial_relations;
    use crate::perception::{
        BoundingBox, Modality, Observation, ObservationKind, PerceptionResult,
        SpatialRelation, SpatialRelationKind,
    };

    fn observation(id: &str, region: BoundingBox) -> Observation {
        Observation {
            id: id.into(),
            kind: ObservationKind::Object,
            content: id.into(),
            confidence: 0.9,
            timestamp_ms: None,
            region: Some(region),
        }
    }

    fn result(observations: Vec<Observation>) -> PerceptionResult {
        PerceptionResult {
            modality: Modality::Image,
            summary: "scene".into(),
            observations,
            spatial_relations: Vec::new(),
            timeline: Vec::new(),
            warnings: Vec::new(),
        }
    }

    #[test]
    fn derives_containment_and_direction_from_boxes() {
        let mut value = result(vec![
            observation("panel", BoundingBox { x:0.1,y:0.1,width:0.8,height:0.8 }),
            observation("button", BoundingBox { x:0.2,y:0.3,width:0.1,height:0.1 }),
            observation("icon", BoundingBox { x:0.8,y:0.4,width:0.05,height:0.05 }),
        ]);
        infer_missing_spatial_relations(&mut value, 8);
        assert!(value.spatial_relations.iter().any(|r|
            r.from_observation == "panel"
            && r.to_observation == "button"
            && r.relation == SpatialRelationKind::Contains
        ));
        assert!(value.spatial_relations.iter().any(|r|
            r.from_observation == "button"
            && r.to_observation == "icon"
            && r.relation == SpatialRelationKind::RightOf
        ));
    }

    #[test]
    fn preserves_semantic_relations_and_obeys_budget() {
        let mut value = result(vec![
            observation("left", BoundingBox { x:0.0,y:0.0,width:0.1,height:0.1 }),
            observation("right", BoundingBox { x:0.8,y:0.0,width:0.1,height:0.1 }),
            observation("bottom", BoundingBox { x:0.2,y:0.8,width:0.1,height:0.1 }),
        ]);
        value.spatial_relations.push(SpatialRelation {
            from_observation: "left".into(),
            relation: SpatialRelationKind::LeftOf,
            to_observation: "right".into(),
            confidence: 0.9,
        });

        infer_missing_spatial_relations(&mut value, 1);
        assert_eq!(value.spatial_relations.len(), 1);
        infer_missing_spatial_relations(&mut value, 3);
        assert_eq!(value.spatial_relations.len(), 3);
    }

    #[test]
    fn requires_valid_boxes() {
        let mut value = result(vec![
            observation("a", BoundingBox { x:0.0,y:0.0,width:0.1,height:0.1 }),
            Observation {
                region: None,
                ..observation("b", BoundingBox { x:0.8,y:0.0,width:0.1,height:0.1 })
            },
            observation("invalid", BoundingBox { x:0.9,y:0.9,width:0.2,height:0.2 }),
        ]);
        infer_missing_spatial_relations(&mut value, 8);
        assert!(value.spatial_relations.is_empty());
    }
}

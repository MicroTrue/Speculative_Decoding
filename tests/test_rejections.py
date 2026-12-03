from decoding.cached import CachedResult
from evaluation.rejections import verified_positions


def test_only_verified_proposals_with_aligned_reference_prefixes_are_joined():
    result=CachedResult([3,4,5,6,7],rounds=[
        {'output_offset':0,'accepted':1,'correction':1,'bonus':0,'proposed':4},
        {'output_offset':2,'accepted':2,'correction':0,'bonus':1,'proposed':2},
    ])
    observations=verified_positions(result,[3,4,5,6,7])
    assert observations==[{'position':0,'rejected':0},{'position':1,'rejected':1},
                          {'position':2,'rejected':0},{'position':3,'rejected':0}]
    # A target correction that differs from the reference invalidates later prefixes.
    assert verified_positions(result,[3,9,5,6,7])==[{'position':0,'rejected':0},{'position':1,'rejected':1}]

"""add full text search gin index

Revision ID: 1d381863cbd6
Revises: c6a09ec70c4a
Create Date: 2026-12-25 15:04:19.350159

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '1d381863cbd6'
down_revision: Union[str, Sequence[str], None] = 'c6a09ec70c4a'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None



def upgrade() -> None:

    op.execute("""
        CREATE INDEX ix_transcript_chunks_fts
        ON transcript_chunks
        USING GIN (
            to_tsvector('simple'::regconfig, text)
        )
    """)


def downgrade() -> None:

    op.drop_index(
        "ix_transcript_chunks_fts",
        table_name="transcript_chunks"
    )
